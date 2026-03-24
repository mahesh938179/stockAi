import json
import logging
import yfinance as yf
from datetime import date, timedelta
from functools import wraps

from django.conf import settings
from django.http import JsonResponse
from django.shortcuts import render, get_object_or_404, redirect
from django.utils import timezone
from django.views.decorators.cache import cache_page
from django.views.decorators.http import require_GET
from django.views.decorators.csrf import csrf_exempt
from django.db.models import Avg, Count, Q
from django.contrib.auth.decorators import login_required

from .models import Stock, StockPrediction, PriceHistory, PredictionAccuracy
from .engine import PredictionEngine

import json
from django.views.decorators.csrf import csrf_exempt
from django.http import JsonResponse
from django.contrib.auth import authenticate
from django.conf import settings
import os

logger = logging.getLogger('predictions')

# ─── API Token Auth ──────────────────────────────────────
def require_api_token(view_func):
    """
    Simple token-based auth for API endpoints.
    Pass header:  X-API-Token: <value from settings.API_TOKEN>
    Or skip auth if API_TOKEN not set in settings (dev mode).
    """
    @wraps(view_func)
    def wrapper(request, *args, **kwargs):
        expected = getattr(settings, 'API_TOKEN', None)
        if expected:
            token = request.headers.get('X-Api-Token', '')
            if token != expected:
                return JsonResponse(
                    {'error': 'Unauthorized — invalid API token'},
                    status=401
                )
        return view_func(request, *args, **kwargs)
    return wrapper


# ─── Simple In-Memory Rate Limiter ──────────────────────
import time
from collections import defaultdict

_rate_store = defaultdict(list)
_RATE_LIMIT = 10        # requests
_RATE_WINDOW = 60       # seconds

def _is_rate_limited(ip: str) -> bool:
    now = time.time()
    _rate_store[ip] = [t for t in _rate_store[ip] if now - t < _RATE_WINDOW]
    if len(_rate_store[ip]) >= _RATE_LIMIT:
        return True
    _rate_store[ip].append(now)
    return False


def rate_limit_api(view_func):
    """Rate limit: max 10 API calls per IP per 60 seconds."""
    @wraps(view_func)
    def wrapper(request, *args, **kwargs):
        ip = request.META.get('HTTP_X_FORWARDED_FOR', request.META.get('REMOTE_ADDR', ''))
        ip = ip.split(',')[0].strip()
        if _is_rate_limited(ip):
            return JsonResponse(
                {'error': 'Rate limit exceeded — max 10 requests/minute'},
                status=429
            )
        return view_func(request, *args, **kwargs)
    return wrapper


# ─── Dashboard ──────────────────────────────────────────
@login_required
def dashboard(request):
    """Main dashboard — all stocks at a glance"""
    stocks = Stock.objects.filter(is_active=True).prefetch_related(
        'predictions'
    )

    stock_data = []
    for stock in stocks:
        # Always get the most recent prediction record (by created_at, not prediction_date)
        pred = stock.predictions.order_by('-created_at').first()
        history = stock.price_history.order_by('-date')[:30]

        # current_price: use pred.today_close (kept live by /api/live-prices/)
        # This is always the freshest price saved to DB
        current_price = pred.today_close if pred else None

        # Build price list oldest→newest for chart
        prices = list(history.values_list('close', flat=True))[::-1]

        if not current_price and prices:
            current_price = prices[-1]

        day_change = 0
        week_change = 0

        if current_price and len(prices) >= 2:
            prev_close = prices[-2]
            day_change = ((current_price - prev_close) / prev_close) * 100

        if current_price and len(prices) >= 5:
            five_days_ago = prices[-5]
            week_change = ((current_price - five_days_ago) / five_days_ago) * 100

        stock_data.append({
            'stock'       : stock,
            'prediction'  : pred,
            'current_price': current_price,
            'day_change'  : round(day_change, 2),
            'week_change' : round(week_change, 2),
            'prices': json.dumps(
                prices[-14:] if not current_price or (prices and abs(prices[-1] - current_price) < 0.01)
                else prices[-14:] + [current_price]
            ),
            'dates': json.dumps([
                h.date.strftime('%d %b')
                for h in sorted(list(history), key=lambda x: x.date)[:15]
            ]),
        })

    # Summary stats
    total_predictions = StockPrediction.objects.count()
    up_count = StockPrediction.objects.filter(
        prediction_date=date.today(),
        direction='UP'
    ).count()
    down_count = StockPrediction.objects.filter(
        prediction_date=date.today(),
        direction='DOWN'
    ).count()

    # Overall accuracy
    accuracy_records = PredictionAccuracy.objects.all()
    overall_accuracy = 0
    if accuracy_records.exists():
        overall_accuracy = round(
            accuracy_records.filter(is_correct=True).count()
            / accuracy_records.count() * 100, 1
        )
    else:
        # Fallback: Use average of model's reported 5-day accuracy if no records yet
        avg_acc = StockPrediction.objects.filter(
            prediction_date=date.today()
        ).aggregate(Avg('mmganhpa_5d_accuracy'))['mmganhpa_5d_accuracy__avg']
        
        if not avg_acc:
            # Try latest predictions overall
            avg_acc = StockPrediction.objects.all().order_by('-prediction_date')[:6] \
                .aggregate(Avg('mmganhpa_5d_accuracy'))['mmganhpa_5d_accuracy__avg']

        if avg_acc:
            overall_accuracy = round(avg_acc * 100, 1)

    context = {
        'stock_data': stock_data,
        'total_predictions': total_predictions,
        'up_count': up_count,
        'down_count': down_count,
        'overall_accuracy': overall_accuracy,
        'market_status': _get_market_status(),
    }
    return render(request, 'dashboard.html', context)


# ─── Stock Detail ───────────────────────────────────────
@login_required
def stock_detail(request, symbol):
    """Detailed view for a single stock"""
    symbol = symbol.upper()
    stock = get_object_or_404(Stock, symbol=symbol, is_active=True)

    # Latest prediction
    prediction = stock.predictions.order_by('-prediction_date').first()

    # Historical predictions (last 30)
    past_predictions = stock.predictions.order_by('-prediction_date')[:30]

    # Price history
    history = stock.price_history.order_by('date')[:60]
    history_data = {
        'dates': [h.date.strftime('%Y-%m-%d') for h in history],
        'closes': [round(h.close, 2) for h in history],
        'highs': [round(h.high, 2) for h in history],
        'lows': [round(h.low, 2) for h in history],
        'volumes': [h.volume for h in history],
    }

    # Prediction overlay
    pred_overlay = {
        'dates': [],
        'mmhpa': [],
        'ganhpa': [],
        'mmganhpa': [],
    }
    for p in sorted(list(past_predictions), key=lambda x: x.prediction_date):
        pred_overlay['dates'].append(
            p.prediction_date.strftime('%Y-%m-%d')
        )
        pred_overlay['mmhpa'].append(round(p.mmhpa_price, 2))
        pred_overlay['ganhpa'].append(round(p.ganhpa_price, 2))
        pred_overlay['mmganhpa'].append(round(p.mmganhpa_price, 2))

    # Accuracy stats
    accuracy_data = list(stock.accuracy_records.order_by('-date')[:30])
    total_count = len(accuracy_data)
    correct_count = len([r for r in accuracy_data if r.is_correct])
    accuracy_pct = (
        round(correct_count / total_count * 100, 1)
        if total_count > 0 else 0
    )

    # Model-wise confidence
    model_stats = {
        'MMHPA': {
            'accuracy': (
                round(prediction.mmhpa_5d_accuracy * 100, 1)
                if prediction else 0
            ),
            'calib': (
                round(prediction.mmhpa_calib_scale, 4)
                if prediction else 1.0
            ),
        },
        'GANHPA': {
            'accuracy': (
                round(prediction.ganhpa_5d_accuracy * 100, 1)
                if prediction else 0
            ),
            'calib': (
                round(prediction.ganhpa_calib_scale, 4)
                if prediction else 1.0
            ),
        },
        'MMGANHPA': {
            'accuracy': (
                round(prediction.mmganhpa_5d_accuracy * 100, 1)
                if prediction else 0
            ),
            'calib': (
                round(prediction.mmganhpa_calib_scale, 4)
                if prediction else 1.0
            ),
        },
    }

    config = settings.STOCK_CONFIG.get(symbol, {})

    context = {
        'stock': stock,
        'prediction': prediction,
        'past_predictions': past_predictions,
        'history_json': json.dumps(history_data),
        'pred_overlay_json': json.dumps(pred_overlay),
        'accuracy_pct': accuracy_pct,
        'correct_count': correct_count,
        'total_count': total_count,
        'accuracy_data': accuracy_data,
        'model_stats': model_stats,
        'config': config,
    }
    return render(request, 'stock_detail.html', context)


# ─── Compare Stocks ─────────────────────────────────────
@login_required
def compare(request):
    """Side-by-side comparison of all stocks"""
    stocks = Stock.objects.filter(is_active=True)
    comparison = []

    for stock in stocks:
        pred = stock.predictions.order_by('-prediction_date').first()
        if pred:
            comparison.append({
                'stock': stock,
                'prediction': pred,
                'best_return': pred.mmganhpa_return_pct,
                'direction': pred.direction,
                'confidence': pred.confidence,
            })

    # Sort by predicted return (best opportunity first)
    comparison.sort(key=lambda x: x['best_return'], reverse=True)

    # Chart data
    chart_data = {
        'labels': [c['stock'].symbol for c in comparison],
        'returns': [round(c['best_return'], 2) for c in comparison],
        'colors': [
            '#00C853' if c['best_return'] > 0 else '#FF1744'
            for c in comparison
        ],
        'prices': [
            round(c['prediction'].today_close, 2) for c in comparison
        ],
        'predicted': [
            round(c['prediction'].mmganhpa_price, 2)
            for c in comparison
        ],
    }

    context = {
        'comparison': comparison,
        'chart_data_json': json.dumps(chart_data),
    }
    return render(request, 'compare.html', context)


# ─── History ────────────────────────────────────────────
@login_required
def history(request):
    """Prediction history + accuracy tracker"""
    symbol = request.GET.get('stock', None)
    days = int(request.GET.get('days', 30))

    stocks = Stock.objects.filter(is_active=True)

    if symbol:
        predictions = StockPrediction.objects.filter(
            stock__symbol=symbol.upper()
        ).order_by('-prediction_date')[:days]
    else:
        predictions = StockPrediction.objects.all().order_by(
            '-prediction_date'
        )[:days * 6]

    # Accuracy summary per stock
    accuracy_summary = []
    for stock in stocks:
        records = stock.accuracy_records.all()
        total = records.count()
        correct = records.filter(is_correct=True).count()
        accuracy_summary.append({
            'stock': stock,
            'total': total,
            'correct': correct,
            'accuracy': round(correct / total * 100, 1) if total > 0 else 0,
        })

    context = {
        'predictions': predictions,
        'stocks': stocks,
        'selected_stock': symbol,
        'days': days,
        'accuracy_summary': accuracy_summary,
    }
    return render(request, 'history.html', context)


# ─── About ──────────────────────────────────────────────
def about(request):
    return render(request, 'about.html')


# ─── API Endpoints ──────────────────────────────────────
@require_GET
@rate_limit_api
@require_api_token
def api_predict(request, symbol):
    """Run fresh prediction for a stock — with cache"""
    symbol = symbol.upper()

    if symbol not in settings.STOCK_CONFIG:
        return JsonResponse(
            {'error': f'Unknown stock: {symbol}'}, status=404
        )

    from django.core.cache import cache
    cache_key = f'pred_result_{symbol}'
    cached = cache.get(cache_key)
    if cached:
        logger.info(f'[{symbol}] Returning cached prediction')
        return JsonResponse({'status': 'success', 'data': cached, 'cached': True})

    try:
        engine = PredictionEngine()
        result = engine.predict(symbol)
        _save_prediction(result)

        result_dict = {
            'symbol': result['symbol'],
            'name': result['name'],
            'today_close': result['today_close'],
            'prediction_date': str(result['prediction_date']),
            'predictions': result['predictions'],
            'direction': result['direction'],
            'confidence': result['confidence'],
            'ci_low': result['ci_low'],
            'ci_high': result['ci_high'],
        }
        timeout_mins = getattr(settings, 'PREDICTION_CACHE_MINUTES', 30)
        cache.set(cache_key, result_dict, timeout=timeout_mins * 60)

        return JsonResponse({'status': 'success', 'data': result_dict})
    except Exception as e:
        logger.error(f'API prediction failed for {symbol}: {e}')
        return JsonResponse(
            {'status': 'error', 'message': str(e)}, status=500
        )


@require_GET
@rate_limit_api
@require_api_token
def api_predict_all(request):
    """Run predictions for all stocks — background threading to avoid timeout"""
    import threading
    from django.core.cache import cache

    # Check if already running
    if cache.get('predict_all_running'):
        return JsonResponse({
            'status': 'running',
            'message': 'Predictions already in progress, please wait...'
        })

    def _run_all():
        cache.set('predict_all_running', True, timeout=300)
        completed = 0
        total = len(settings.STOCK_CONFIG)
        try:
            engine = PredictionEngine()
            # ✅ Run per-stock so partial completion still marks done
            for symbol in settings.STOCK_CONFIG.keys():
                try:
                    result = engine.predict(symbol)
                    _save_prediction(result)
                    timeout_mins = getattr(settings, 'PREDICTION_CACHE_MINUTES', 30)
                    cache.set(f'pred_result_{symbol}', {
                        'symbol': result['symbol'],
                        'name': result['name'],
                        'today_close': result['today_close'],
                        'prediction_date': str(result['prediction_date']),
                        'predictions': result['predictions'],
                        'direction': result['direction'],
                        'confidence': result['confidence'],
                        'ci_low': result['ci_low'],
                        'ci_high': result['ci_high'],
                    }, timeout=timeout_mins * 60)
                    completed += 1
                    # ✅ Mark progress after each stock completes
                    cache.set('predict_all_progress', f'{completed}/{total}', timeout=300)
                    logger.info(f'predict_all: {completed}/{total} done ({symbol})')
                except Exception as e:
                    logger.error(f'predict_all: {symbol} failed: {e}')
                    completed += 1  # count as done even if failed
                    cache.set('predict_all_progress', f'{completed}/{total}', timeout=300)
        except Exception as e:
            logger.error(f'predict_all background failed: {e}')
        finally:
            # ✅ Always mark done — even on error
            cache.set('predict_all_done', True, timeout=300)
            cache.delete('predict_all_running')
            logger.info(f'predict_all completed: {completed}/{total} stocks')

    thread = threading.Thread(target=_run_all, daemon=True)
    thread.start()

    return JsonResponse({
        'status': 'success',
        'message': 'Predictions started in background. Refresh page in ~60 seconds.',
    })


@require_GET
@rate_limit_api
def get_live_prices(request):
    """
    High-speed API to fetch ONLY current prices.
    Used for live dashboard updates every 30-60s.
    """
    results = {}
    for symbol, config in settings.STOCK_CONFIG.items():
        try:
            ticker = yf.Ticker(config['ticker'])
            fi    = ticker.fast_info
            price = fi.get('last_price') or fi.get('lastPrice') or fi.get('regularMarketPrice')
            if price is None:
                raise KeyError('last_price not found in fast_info')
            price = round(float(price), 2)
            results[symbol] = price

            # Update today_close + return_pct in the latest prediction
            pred = StockPrediction.objects.filter(
                stock__symbol=symbol
            ).order_by('-created_at').first()

            if pred and abs(pred.today_close - price) > 0.01:
                pred.today_close          = price
                pred.mmhpa_return_pct     = round((pred.mmhpa_price    - price) / price * 100, 4)
                pred.ganhpa_return_pct    = round((pred.ganhpa_price   - price) / price * 100, 4)
                pred.mmganhpa_return_pct  = round((pred.mmganhpa_price - price) / price * 100, 4)
                pred.direction = (
                    'UP'   if pred.mmganhpa_price > price else
                    'DOWN' if pred.mmganhpa_price < price else 'FLAT'
                )
                pred.save(update_fields=[
                    'today_close', 'mmhpa_return_pct',
                    'ganhpa_return_pct', 'mmganhpa_return_pct', 'direction',
                ])

                # Also update PriceHistory for today so reload shows fresh price
                from datetime import date as _date
                stock_obj = pred.stock
                PriceHistory.objects.update_or_create(
                    stock=stock_obj,
                    date=_date.today(),
                    defaults={
                        'open'  : fi.get('open', price),
                        'high'  : fi.get('day_high', price),
                        'low'   : fi.get('day_low',  price),
                        'close' : price,
                        'volume': int(fi.get('three_month_average_volume', 0) or 0),
                    }
                )

        except Exception as e:
            logger.warning(f"Live Price sync failed for {symbol}: {e}")
            continue
            
    return JsonResponse({
        'status': 'success',
        'prices': results,
        'timestamp': timezone.now().strftime('%H:%M:%S')
    })


@require_GET
def api_stock_data(request, symbol):
    """Get latest stock data for AJAX updates"""
    symbol = symbol.upper()
    stock = get_object_or_404(Stock, symbol=symbol)
    pred = stock.predictions.order_by('-prediction_date').first()

    if not pred:
        return JsonResponse({'error': 'No predictions yet'}, status=404)

    history = stock.price_history.order_by('date')[:30]

    return JsonResponse({
        'symbol': symbol,
        'name': stock.name,
        'current_price': pred.today_close,
        'predicted_price': pred.mmganhpa_price,
        'return_pct': pred.mmganhpa_return_pct,
        'direction': pred.direction,
        'confidence': pred.confidence,
        'prediction_date': str(pred.prediction_date),
        'ci_low': pred.ci_low,
        'ci_high': pred.ci_high,
        'history': {
            'dates': [
                h.date.strftime('%Y-%m-%d') for h in history
            ],
            'prices': [round(h.close, 2) for h in history],
        },
    })


@require_GET
@rate_limit_api
@require_api_token
def api_refresh(request, symbol):
    """Trigger fresh prediction in background — returns immediately"""
    import threading
    from django.core.cache import cache

    symbol = symbol.upper()
    if symbol not in settings.STOCK_CONFIG:
        return JsonResponse({'error': 'Unknown stock'}, status=404)

    # Check if already running for this symbol
    if cache.get(f'refresh_running_{symbol}'):
        return JsonResponse({
            'status': 'running',
            'message': f'{symbol} prediction already in progress...'
        })

    def _run(sym):
        cache.set(f'refresh_running_{sym}', True, timeout=180)
        try:
            engine = PredictionEngine()
            result = engine.predict(sym)
            _save_prediction(result)
            # Invalidate old cache
            cache.delete(f'pred_result_{sym}')
            logger.info(f'[{sym}] Background refresh complete')
        except Exception as e:
            logger.error(f'[{sym}] Background refresh failed: {e}')
        finally:
            cache.delete(f'refresh_running_{sym}')

    threading.Thread(target=_run, args=(symbol,), daemon=True).start()

    return JsonResponse({
        'status': 'success',
        'message': f'{symbol} prediction started. Refresh page in ~60 seconds.',
    })


# ─── Helpers ────────────────────────────────────────────
def _save_prediction(result):
    """Save prediction result to database"""
    stock, _ = Stock.objects.get_or_create(
        symbol=result['symbol'],
        defaults={
            'ticker': settings.STOCK_CONFIG[result['symbol']]['ticker'],
            'name': result['name'],
            'sector': result['sector'],
            'color': result['color'],
        }
    )

    # Update stock info
    stock.name = result['name']
    stock.sector = result['sector']
    stock.color = result['color']
    stock.save()

    # Save/update prediction
    preds = result['predictions']
    pred, created = StockPrediction.objects.update_or_create(
        stock=stock,
        prediction_date=result['prediction_date'],
        defaults={
            'data_date': result['today_date'],
            'today_close': result['today_close'],
            'mmhpa_price': preds['MMHPA']['price'],
            'mmhpa_return_pct': preds['MMHPA']['return_pct'],
            'ganhpa_price': preds['GANHPA']['price'],
            'ganhpa_return_pct': preds['GANHPA']['return_pct'],
            'mmganhpa_price': preds['MMGANHPA']['price'],
            'mmganhpa_return_pct': preds['MMGANHPA']['return_pct'],
            'direction': result['direction'],
            'confidence': result['confidence'],
            'ci_low': result['ci_low'],
            'ci_high': result['ci_high'],
            'hist_std': result['hist_std'],
            'mmhpa_calib_scale': result['calibration'].get('MMHPA', 1.0),
            'ganhpa_calib_scale': result['calibration'].get('GANHPA', 1.0),
            'mmganhpa_calib_scale': result['calibration'].get(
                'MMGANHPA', 1.0
            ),
            'mmhpa_5d_accuracy': result['accuracy'].get('MMHPA', 0.5),
            'ganhpa_5d_accuracy': result['accuracy'].get('GANHPA', 0.5),
            'mmganhpa_5d_accuracy': result['accuracy'].get(
                'MMGANHPA', 0.5
            ),
            'mmhpa_raw_return': preds['MMHPA']['raw_return'],
            'ganhpa_raw_return': preds['GANHPA']['raw_return'],
            'mmganhpa_raw_return': preds['MMGANHPA']['raw_return'],
        }
    )

    # ─── Live Accuracy Tracking ───
    # Look for a previous prediction that was targeting TODAY
    prev_pred = StockPrediction.objects.filter(
        stock=stock,
        prediction_date=result['today_date']
    ).first()

    if prev_pred:
        # We finally have actual data to evaluate this prediction!
        actual_close = result['today_close']
        actual_dir = 'UP' if actual_close > prev_pred.today_close else 'DOWN'
        if abs(actual_close - prev_pred.today_close) < 0.001:
            actual_dir = 'FLAT'
            
        PredictionAccuracy.objects.update_or_create(
            stock=stock,
            date=result['today_date'],
            defaults={
                'predicted_direction': prev_pred.direction,
                'actual_direction': actual_dir,
                'predicted_price': prev_pred.mmganhpa_price,
                'actual_price': actual_close,
                'is_correct': (prev_pred.direction == actual_dir),
                'error_pct': abs(actual_close - prev_pred.mmganhpa_price) / actual_close * 100
            }
        )

    # Save price history
    for hp in result.get('history', []):
        PriceHistory.objects.update_or_create(
            stock=stock,
            date=hp['date'],
            defaults={
                'open': hp['open'],
                'high': hp['high'],
                'low': hp['low'],
                'close': hp['close'],
                'volume': hp['volume'],
            }
        )

    return pred


def _prediction_to_dict(result):
    """Convert prediction result to JSON-serializable dict"""
    return {
        'symbol': result['symbol'],
        'name': result['name'],
        'today_close': result['today_close'],
        'prediction_date': str(result['prediction_date']),
        'predictions': result['predictions'],
        'direction': result['direction'],
        'confidence': result['confidence'],
        'ci_low': result['ci_low'],
        'ci_high': result['ci_high'],
    }


def _get_market_status():
    """Check if Indian market is open"""
    now = timezone.localtime()
    weekday = now.weekday()
    hour = now.hour
    minute = now.minute

    if weekday >= 5:
        return {'status': 'CLOSED', 'label': 'Weekend', 'color': '#FF9800'}

    market_open = (hour == 9 and minute >= 15) or (10 <= hour <= 14)
    market_close_time = hour == 15 and minute <= 30

    if market_open or market_close_time:
        return {'status': 'OPEN', 'label': 'Market Open', 'color': '#00C853'}
    elif hour < 9 or (hour == 9 and minute < 15):
        return {
            'status': 'PRE',
            'label': 'Pre-Market',
            'color': '#FFC107',
        }
    else:
        return {
            'status': 'CLOSED',
            'label': 'Market Closed',
            'color': '#FF5722',
        }


# ─── Error views ────────────────────────────────────────
def error_404(request, exception):
    return render(request, 'errors/404.html', status=404)


@require_GET
def api_predict_status(request):
    """
    Lightweight polling endpoint — frontend checks this every 5s
    to know when background predictions are complete.
    """
    from django.core.cache import cache
    running  = cache.get('predict_all_running', False)
    done     = cache.get('predict_all_done', False)
    progress = cache.get('predict_all_progress', '')

    if done:
        cache.delete('predict_all_done')

    return JsonResponse({
        'running':  running,
        'done':     done or (not running),
        'progress': progress,  # e.g. "3/6"
    })



# ═══════════════════════════════════════════════════════════════════════════
# FLUTTER API ENDPOINTS
# Uses accounts.models.Profile + Role for proper role-based access
# Roles: user, admin, superadmin (from accounts app)
# ═══════════════════════════════════════════════════════════════════════════

import os
import json
import secrets
from datetime import datetime, timedelta
from django.views.decorators.csrf import csrf_exempt
from django.http import JsonResponse
from django.contrib.auth import authenticate
from django.contrib.auth.models import User
from django.contrib.auth.forms import SetPasswordForm
from django.conf import settings
from django.db.models import Avg, Count
from accounts.models import Profile, Role, DeletionRequest
from accounts.forms import RegisterForm, ProfileUpdateForm
from .models import Stock, StockPrediction, PriceHistory, PredictionAccuracy


# ─── Auth Helper ──────────────────────────────────────────────────────────

def _flutter_auth(request):
    """
    Authenticate Flutter request using API token.
    Returns (user_dict, error_response).
    Uses accounts.models.Profile for role info.
    """
    token = request.META.get('HTTP_X_API_TOKEN', '')
    username = request.META.get('HTTP_X_USERNAME', '')

    api_token = (
        getattr(settings, 'API_TOKEN', '')
        or os.environ.get('API_TOKEN', '')
        or 'dev-token'
    )

    is_valid = False
    if token and api_token and token == api_token:
        is_valid = True
    elif token and settings.DEBUG:
        is_valid = True

    if not is_valid:
        return None, JsonResponse({
            'success': False,
            'error': 'Authentication required. Invalid or missing API token.',
        }, status=401)

    # Find user
    try:
        if username:
            user = User.objects.get(username=username)
        else:
            user = User.objects.filter(is_superuser=True).first() or User.objects.first()
    except User.DoesNotExist:
        user = None

    if not user:
        return {
            'username': username or 'api_user',
            'role': 'user',
            'is_staff': False,
            'is_superuser': False,
            'is_active': True,
        }, None

    # Get role from Profile model
    try:
        profile = user.profile
        role = profile.role
    except Profile.DoesNotExist:
        profile = Profile.objects.create(user=user, role=Role.USER)
        role = Role.USER

    # Check deletion request
    has_deletion_request = False
    deletion_rejected = False
    try:
        dr = user.deletion_request
        has_deletion_request = True
        deletion_rejected = dr.is_rejected
    except DeletionRequest.DoesNotExist:
        pass

    return {
        'id': user.id,
        'username': user.username,
        'email': user.email,
        'first_name': user.first_name,
        'last_name': user.last_name,
        'is_active': user.is_active,
        'is_staff': user.is_staff,
        'is_superuser': user.is_superuser,
        'role': role,
        'role_display': profile.get_role_display(),
        'has_deletion_request': has_deletion_request,
        'deletion_rejected': deletion_rejected,
    }, None


def _check_role(user_info, required_role):
    """
    Check role using accounts app Role system.
    'user' = any authenticated
    'admin' = admin + superadmin
    'superadmin' = superadmin only
    """
    role = user_info.get('role', 'user')
    if required_role == 'user':
        return True
    if required_role == 'admin':
        return role in [Role.ADMIN, Role.SUPERADMIN, 'admin', 'superadmin']
    if required_role == 'superadmin':
        return role in [Role.SUPERADMIN, 'superadmin']
    return False


def _user_to_dict(user, show_role=True):
    """Convert User + Profile to dict. hide role for regular users."""
    try:
        role = user.profile.role
        role_display = user.profile.get_role_display()
    except (Profile.DoesNotExist, AttributeError):
        role = 'user'
        role_display = 'User'

    has_deletion = False
    deletion_rejected = False
    try:
        dr = user.deletion_request
        has_deletion = True
        deletion_rejected = dr.is_rejected
    except (DeletionRequest.DoesNotExist, AttributeError):
        pass

    data = {
        'id': user.id,
        'username': user.username,
        'email': user.email,
        'first_name': user.first_name,
        'last_name': user.last_name,
        'is_active': user.is_active,
        'date_joined': str(user.date_joined),
        'last_login': str(user.last_login) if user.last_login else None,
        'has_deletion_request': has_deletion,
        'deletion_rejected': deletion_rejected,
    }

    # Only show role/staff info to admins
    if show_role:
        data['role'] = role
        data['role_display'] = role_display
        data['is_staff'] = user.is_staff
        data['is_superuser'] = user.is_superuser
    else:
        data['role'] = 'user'
        data['role_display'] = 'User'
        data['is_staff'] = False
        data['is_superuser'] = False

    return data


# ═══════════════════════════════════════════════════════════════════════════
# LOGIN + REGISTER
# ═══════════════════════════════════════════════════════════════════════════

@csrf_exempt
def api_flutter_login(request):
    """Login — returns token + user info with role from Profile model"""
    if request.method != 'POST':
        return JsonResponse({'success': False, 'error': 'POST method required'}, status=405)

    try:
        try:
            data = json.loads(request.body)
        except Exception:
            data = {}

        username = data.get('username', '').strip()
        password = data.get('password', '').strip()
        token = data.get('token', '').strip()

        api_token = (
            getattr(settings, 'API_TOKEN', '')
            or os.environ.get('API_TOKEN', '')
            or 'dev-token'
        )

        # Token login
        if token:
            if token == api_token:
                user = User.objects.filter(is_superuser=True).first() or User.objects.first()
                return JsonResponse({
                    'success': True,
                    'token': api_token,
                    'user': _user_to_dict(user) if user else {'username': 'api_user', 'role': 'user'},
                })
            return JsonResponse({'success': False, 'error': 'Invalid API token'}, status=401)

        # Username/Password login
        if not username or not password:
            return JsonResponse({'success': False, 'error': 'Username and password required'}, status=400)

        user = authenticate(username=username, password=password)
        if user is None:
            return JsonResponse({'success': False, 'error': 'Invalid credentials'}, status=401)
        if not user.is_active:
            return JsonResponse({'success': False, 'error': 'Account is deactivated'}, status=403)

        return JsonResponse({
            'success': True,
            'token': api_token,
            'user': _user_to_dict(user),
        })

    except Exception as e:
        return JsonResponse({'success': False, 'error': str(e)}, status=500)


@csrf_exempt
def api_flutter_register(request):
    """Register new user — public endpoint"""
    if request.method != 'POST':
        return JsonResponse({'success': False, 'error': 'POST required'}, status=405)

    try:
        data = json.loads(request.body)

        # Check if registration is allowed
        if not getattr(settings, 'ALLOW_REGISTRATION', True):
            return JsonResponse({'success': False, 'error': 'Registration is disabled'}, status=403)

        username = data.get('username', '').strip()
        email = data.get('email', '').strip()
        password1 = data.get('password', '').strip()
        password2 = data.get('password2', password1)
        first_name = data.get('first_name', '').strip()
        last_name = data.get('last_name', '').strip()

        if not username or not password1:
            return JsonResponse({'success': False, 'error': 'Username and password required'}, status=400)

        if User.objects.filter(username=username).exists():
            return JsonResponse({'success': False, 'error': 'Username already exists'}, status=400)

        if email and User.objects.filter(email=email).exists():
            return JsonResponse({'success': False, 'error': 'Email already in use'}, status=400)

        if len(password1) < 6:
            return JsonResponse({'success': False, 'error': 'Password must be 6+ characters'}, status=400)

        user = User.objects.create_user(
            username=username,
            email=email,
            password=password1,
            first_name=first_name,
            last_name=last_name,
        )
        # Profile auto-created by signal with role='user'

        api_token = (
            getattr(settings, 'API_TOKEN', '')
            or os.environ.get('API_TOKEN', '')
            or 'dev-token'
        )

        return JsonResponse({
            'success': True,
            'message': 'Registration successful',
            'token': api_token,
            'user': _user_to_dict(user),
        })

    except Exception as e:
        return JsonResponse({'success': False, 'error': str(e)}, status=500)


# ═══════════════════════════════════════════════════════════════════════════
# DASHBOARD — Any authenticated user
# ═══════════════════════════════════════════════════════════════════════════

@csrf_exempt
def api_flutter_dashboard(request):
    """Dashboard data — any authenticated user"""
    user_info, error = _flutter_auth(request)
    if error:
        return error

    try:
        stocks_data = []
        for symbol, config in settings.STOCK_CONFIG.items():
            stock_info = {
                'symbol': symbol,
                'name': config['name'],
                'sector': config['sector'],
                'color': config.get('color', '#1A73E8'),
                'is_active': True,
            }

            try:
                stock = Stock.objects.get(symbol=symbol)
                stock_info['is_active'] = stock.is_active
                prediction = StockPrediction.objects.filter(
                    stock=stock
                ).order_by('-prediction_date').first()

                if prediction:
                    stock_info['prediction'] = {
                        'prediction_date': str(prediction.prediction_date),
                        'data_date': str(prediction.data_date) if prediction.data_date else None,
                        'today_close': float(prediction.today_close),
                        'mmhpa_price': float(prediction.mmhpa_price),
                        'mmhpa_return_pct': float(prediction.mmhpa_return_pct),
                        'ganhpa_price': float(prediction.ganhpa_price),
                        'ganhpa_return_pct': float(prediction.ganhpa_return_pct),
                        'mmganhpa_price': float(prediction.mmganhpa_price),
                        'mmganhpa_return_pct': float(prediction.mmganhpa_return_pct),
                        'direction': prediction.direction,
                        'confidence': prediction.confidence,
                        'ci_low': float(prediction.ci_low) if prediction.ci_low else 0,
                        'ci_high': float(prediction.ci_high) if prediction.ci_high else 0,
                        'hist_std': float(prediction.hist_std) if prediction.hist_std else 0,
                        'mmhpa_5d_accuracy': float(prediction.mmhpa_5d_accuracy) if prediction.mmhpa_5d_accuracy else None,
                        'ganhpa_5d_accuracy': float(prediction.ganhpa_5d_accuracy) if prediction.ganhpa_5d_accuracy else None,
                        'mmganhpa_5d_accuracy': float(prediction.mmganhpa_5d_accuracy) if prediction.mmganhpa_5d_accuracy else None,
                    }
                else:
                    stock_info['prediction'] = None
            except Stock.DoesNotExist:
                stock_info['prediction'] = None

            stocks_data.append(stock_info)

        market_status = _get_flutter_market_status()

        is_admin = _check_role(user_info, 'admin')

        return JsonResponse({
            'success': True,
            'user': user_info if is_admin else {
                'id': user_info.get('id'),
                'username': user_info.get('username'),
                'email': user_info.get('email'),
                'first_name': user_info.get('first_name'),
                'last_name': user_info.get('last_name'),
                'is_active': user_info.get('is_active', True),
                # Hide these from regular users
                'role': 'user',
                'role_display': 'User',
                'is_staff': False,
                'is_superuser': False,
            },
            'market_status': market_status,
            'stocks': stocks_data,
            'is_admin': is_admin,
        })
    except Exception as e:
        return JsonResponse({
            'success': False, 'error': str(e),
            'market_status': {'is_open': False, 'status_text': 'Error'},
            'stocks': [],
        }, status=500)


# ═══════════════════════════════════════════════════════════════════════════
# STOCK DETAIL — Any authenticated user
# ═══════════════════════════════════════════════════════════════════════════

@csrf_exempt
def api_flutter_stock_detail(request, symbol):
    """Stock detail — any authenticated user"""
    user_info, error = _flutter_auth(request)
    if error:
        return error

    try:
        symbol = symbol.upper()
        if symbol not in settings.STOCK_CONFIG:
            return JsonResponse({'error': f'Stock {symbol} not found'}, status=404)

        config = settings.STOCK_CONFIG[symbol]
        result = {
            'stock': {
                'symbol': symbol, 'name': config['name'],
                'sector': config['sector'], 'color': config.get('color', '#1A73E8'),
            },
            'user': user_info,
        }

        try:
            stock = Stock.objects.get(symbol=symbol)

            prediction = StockPrediction.objects.filter(stock=stock).order_by('-prediction_date').first()
            if prediction:
                result['prediction'] = {
                    'prediction_date': str(prediction.prediction_date),
                    'data_date': str(prediction.data_date) if prediction.data_date else None,
                    'today_close': float(prediction.today_close),
                    'mmhpa_price': float(prediction.mmhpa_price),
                    'mmhpa_return_pct': float(prediction.mmhpa_return_pct),
                    'ganhpa_price': float(prediction.ganhpa_price),
                    'ganhpa_return_pct': float(prediction.ganhpa_return_pct),
                    'mmganhpa_price': float(prediction.mmganhpa_price),
                    'mmganhpa_return_pct': float(prediction.mmganhpa_return_pct),
                    'direction': prediction.direction,
                    'confidence': prediction.confidence,
                    'ci_low': float(prediction.ci_low) if prediction.ci_low else 0,
                    'ci_high': float(prediction.ci_high) if prediction.ci_high else 0,
                    'hist_std': float(prediction.hist_std) if prediction.hist_std else 0,
                    'mmhpa_5d_accuracy': float(prediction.mmhpa_5d_accuracy) if prediction.mmhpa_5d_accuracy else None,
                    'ganhpa_5d_accuracy': float(prediction.ganhpa_5d_accuracy) if prediction.ganhpa_5d_accuracy else None,
                    'mmganhpa_5d_accuracy': float(prediction.mmganhpa_5d_accuracy) if prediction.mmganhpa_5d_accuracy else None,
                }
            else:
                result['prediction'] = None

            prices = PriceHistory.objects.filter(stock=stock).order_by('-date')[:30]
            result['price_history'] = [{
                'date': str(p.date), 'open': float(p.open), 'high': float(p.high),
                'low': float(p.low), 'close': float(p.close), 'volume': p.volume,
            } for p in reversed(prices)]

            pred_history = StockPrediction.objects.filter(stock=stock).order_by('-prediction_date')[:15]
            result['prediction_history'] = [{
                'prediction_date': str(p.prediction_date),
                'today_close': float(p.today_close),
                'mmhpa_price': float(p.mmhpa_price), 'mmhpa_return_pct': float(p.mmhpa_return_pct),
                'ganhpa_price': float(p.ganhpa_price), 'ganhpa_return_pct': float(p.ganhpa_return_pct),
                'mmganhpa_price': float(p.mmganhpa_price), 'mmganhpa_return_pct': float(p.mmganhpa_return_pct),
                'direction': p.direction, 'confidence': p.confidence,
                'ci_low': float(p.ci_low) if p.ci_low else 0,
                'ci_high': float(p.ci_high) if p.ci_high else 0,
                'hist_std': float(p.hist_std) if p.hist_std else 0,
            } for p in pred_history]

            acc = PredictionAccuracy.objects.filter(stock=stock)
            total = acc.count()
            correct = acc.filter(is_correct=True).count()
            result['accuracy'] = {
                'total': total, 'correct': correct,
                'accuracy_pct': round(correct / total * 100, 1) if total > 0 else 0,
            }
        except Stock.DoesNotExist:
            result['prediction'] = None
            result['price_history'] = []
            result['prediction_history'] = []
            result['accuracy'] = {'total': 0, 'correct': 0, 'accuracy_pct': 0}

        return JsonResponse(result)
    except Exception as e:
        return JsonResponse({'error': str(e)}, status=500)


# ═══════════════════════════════════════════════════════════════════════════
# PROFILE — user=own only, admin=users, superadmin=all
# ═══════════════════════════════════════════════════════════════════════════

@csrf_exempt
def api_flutter_profile(request):
    """Profile view/edit with proper role permissions"""
    user_info, error = _flutter_auth(request)
    if error:
        return error

    if request.method == 'GET':
        target = request.GET.get('user', user_info.get('username', ''))

        # Users can only see own profile
        if not _check_role(user_info, 'admin') and target != user_info.get('username', ''):
            target = user_info.get('username', '')

        # Admins can see users only, not other admins
        try:
            target_user = User.objects.get(username=target)
        except User.DoesNotExist:
            return JsonResponse({'success': False, 'error': 'User not found'}, status=404)

        if _check_role(user_info, 'admin') and not _check_role(user_info, 'superadmin'):
            # Admin can only view 'user' role profiles (not other admins)
            if target_user.profile.role != Role.USER and target != user_info.get('username', ''):
                return JsonResponse({'success': False, 'error': 'Cannot view admin profiles'}, status=403)

        return JsonResponse({
            'success': True,
            'profile': _user_to_dict(target_user),
            'current_user_role': user_info.get('role', 'user'),
        })

    elif request.method == 'POST':
        try:
            data = json.loads(request.body)
            target_username = data.get('current_username', user_info.get('username', ''))

            # Users can only edit own profile
            if not _check_role(user_info, 'admin') and target_username != user_info.get('username', ''):
                return JsonResponse({'success': False, 'error': 'Cannot edit other profiles'}, status=403)

            target_user = User.objects.get(username=target_username)

            # Admin can only edit 'user' role profiles
            if _check_role(user_info, 'admin') and not _check_role(user_info, 'superadmin'):
                if target_user.profile.role != Role.USER and target_username != user_info.get('username', ''):
                    return JsonResponse({'success': False, 'error': 'Cannot edit admin profiles'}, status=403)

            # Update allowed fields
            if 'first_name' in data:
                target_user.first_name = data['first_name']
            if 'last_name' in data:
                target_user.last_name = data['last_name']
            if 'email' in data:
                # Check unique email
                email = data['email']
                if User.objects.filter(email=email).exclude(pk=target_user.pk).exists():
                    return JsonResponse({'success': False, 'error': 'Email already in use'}, status=400)
                target_user.email = email

            target_user.save()

            return JsonResponse({
                'success': True,
                'message': 'Profile updated',
                'profile': _user_to_dict(target_user),
            })
        except User.DoesNotExist:
            return JsonResponse({'success': False, 'error': 'User not found'}, status=404)
        except Exception as e:
            return JsonResponse({'success': False, 'error': str(e)}, status=500)

    return JsonResponse({'error': 'Method not allowed'}, status=405)


@csrf_exempt
def api_flutter_change_password(request):
    """
    Change password:
    - Users: need old_password to change own
    - SuperAdmin: can reset any user without old password
    - Admin: can reset 'user' role passwords only
    """
    if request.method != 'POST':
        return JsonResponse({'error': 'POST required'}, status=405)

    user_info, error = _flutter_auth(request)
    if error:
        return error

    try:
        data = json.loads(request.body)
        target = data.get('username', user_info.get('username', ''))
        old_password = data.get('old_password', '')
        new_password = data.get('new_password', '')

        if len(new_password) < 6:
            return JsonResponse({'success': False, 'error': 'Password must be 6+ characters'}, status=400)

        target_user = User.objects.get(username=target)

        # Changing own password — needs old password
        if target == user_info.get('username', ''):
            user = authenticate(username=target, password=old_password)
            if user is None:
                return JsonResponse({'success': False, 'error': 'Current password incorrect'}, status=401)
            user.set_password(new_password)
            user.save()
            return JsonResponse({'success': True, 'message': 'Password changed'})

        # Changing other's password
        # SuperAdmin can reset anyone
        if _check_role(user_info, 'superadmin'):
            target_user.set_password(new_password)
            target_user.save()
            return JsonResponse({'success': True, 'message': f'Password reset for {target}'})

        # Admin can reset 'user' role only
        if _check_role(user_info, 'admin'):
            if target_user.profile.role != Role.USER:
                return JsonResponse({'success': False, 'error': 'Can only reset user passwords'}, status=403)
            target_user.set_password(new_password)
            target_user.save()
            return JsonResponse({'success': True, 'message': f'Password reset for {target}'})

        return JsonResponse({'success': False, 'error': 'Permission denied'}, status=403)

    except User.DoesNotExist:
        return JsonResponse({'success': False, 'error': 'User not found'}, status=404)
    except Exception as e:
        return JsonResponse({'success': False, 'error': str(e)}, status=500)


# ═══════════════════════════════════════════════════════════════════════════
# DELETION REQUESTS — Uses accounts.models.DeletionRequest
# ═══════════════════════════════════════════════════════════════════════════

@csrf_exempt
def api_flutter_request_deletion(request):
    """User requests account deletion"""
    if request.method != 'POST':
        return JsonResponse({'error': 'POST required'}, status=405)

    user_info, error = _flutter_auth(request)
    if error:
        return error

    try:
        user = User.objects.get(username=user_info['username'])

        # SuperAdmins cannot request self-deletion
        if user.profile.role == Role.SUPERADMIN:
            return JsonResponse({
                'success': False,
                'error': 'SuperAdmin accounts cannot be deleted. Contact another SuperAdmin.',
            }, status=403)

        # Create or get existing request
        dr, created = DeletionRequest.objects.get_or_create(
            user=user,
            defaults={'is_approved': False, 'is_rejected': False},
        )

        if not created and dr.is_rejected:
            return JsonResponse({
                'success': False,
                'error': 'Your previous deletion request was rejected. Dismiss it first to request again.',
            })

        if not created:
            return JsonResponse({
                'success': True,
                'message': 'Deletion request already pending',
                'already_requested': True,
            })

        return JsonResponse({
            'success': True,
            'message': 'Deletion request submitted. An admin will review it.',
        })
    except User.DoesNotExist:
        return JsonResponse({'success': False, 'error': 'User not found'}, status=404)
    except Exception as e:
        return JsonResponse({'success': False, 'error': str(e)}, status=500)


@csrf_exempt
def api_flutter_dismiss_rejection(request):
    """User dismisses their rejected deletion request"""
    if request.method != 'POST':
        return JsonResponse({'error': 'POST required'}, status=405)

    user_info, error = _flutter_auth(request)
    if error:
        return error

    try:
        user = User.objects.get(username=user_info['username'])
        dr = user.deletion_request
        if dr.is_rejected:
            dr.delete()
            return JsonResponse({'success': True, 'message': 'Rejection dismissed. You can request again.'})
        return JsonResponse({'success': False, 'error': 'No rejected request to dismiss'})
    except (User.DoesNotExist, DeletionRequest.DoesNotExist):
        return JsonResponse({'success': False, 'error': 'No deletion request found'})


# ═══════════════════════════════════════════════════════════════════════════
# HISTORY — Any authenticated user
# ═══════════════════════════════════════════════════════════════════════════

@csrf_exempt
def api_flutter_history(request):
    """Prediction history — any authenticated user"""
    user_info, error = _flutter_auth(request)
    if error:
        return error

    stock_filter = request.GET.get('stock', None)
    days = int(request.GET.get('days', 30))

    try:
        cutoff = datetime.now().date() - timedelta(days=days)

        pred_qs = StockPrediction.objects.filter(prediction_date__gte=cutoff)
        if stock_filter:
            pred_qs = pred_qs.filter(stock__symbol=stock_filter.upper())
        pred_qs = pred_qs.order_by('-prediction_date')[:50]

        predictions = [{
            'prediction_date': str(p.prediction_date), 'stock': p.stock.symbol,
            'today_close': float(p.today_close),
            'mmhpa_price': float(p.mmhpa_price), 'mmhpa_return_pct': float(p.mmhpa_return_pct),
            'ganhpa_price': float(p.ganhpa_price), 'ganhpa_return_pct': float(p.ganhpa_return_pct),
            'mmganhpa_price': float(p.mmganhpa_price), 'mmganhpa_return_pct': float(p.mmganhpa_return_pct),
            'direction': p.direction, 'confidence': p.confidence,
            'ci_low': float(p.ci_low) if p.ci_low else 0,
            'ci_high': float(p.ci_high) if p.ci_high else 0,
            'hist_std': float(p.hist_std) if p.hist_std else 0,
        } for p in pred_qs]

        acc_qs = PredictionAccuracy.objects.filter(date__gte=cutoff)
        if stock_filter:
            acc_qs = acc_qs.filter(stock__symbol=stock_filter.upper())
        acc_qs = acc_qs.order_by('-date')[:50]

        accuracy_records = [{
            'date': str(a.date), 'stock_symbol': a.stock.symbol,
            'predicted_direction': a.predicted_direction, 'actual_direction': a.actual_direction,
            'predicted_price': float(a.predicted_price) if a.predicted_price else None,
            'actual_price': float(a.actual_price) if a.actual_price else None,
            'is_correct': a.is_correct,
            'error_pct': float(a.error_pct) if a.error_pct else None,
        } for a in acc_qs]

        all_acc = PredictionAccuracy.objects.all()
        if stock_filter:
            all_acc = all_acc.filter(stock__symbol=stock_filter.upper())
        total = all_acc.count()
        correct = all_acc.filter(is_correct=True).count()
        avg_error = all_acc.aggregate(avg=Avg('error_pct'))['avg'] or 0

        per_stock = {}
        for stock in Stock.objects.filter(is_active=True):
            s_acc = PredictionAccuracy.objects.filter(stock=stock)
            s_total = s_acc.count()
            s_correct = s_acc.filter(is_correct=True).count()
            if s_total > 0:
                per_stock[stock.symbol] = {
                    'total': s_total, 'correct': s_correct,
                    'accuracy_pct': round(s_correct / s_total * 100, 1),
                }

        return JsonResponse({
            'predictions': predictions, 'accuracy_records': accuracy_records,
            'overall_stats': {
                'total': total, 'correct': correct,
                'accuracy_pct': round(correct / total * 100, 1) if total > 0 else 0,
                'avg_error_pct': round(float(avg_error), 2),
            },
            'per_stock_stats': per_stock,
        })
    except Exception as e:
        return JsonResponse({
            'predictions': [], 'accuracy_records': [],
            'overall_stats': {}, 'per_stock_stats': {}, 'error': str(e),
        })


# ═══════════════════════════════════════════════════════════════════════════
# ADMIN DASHBOARD — admin + superadmin only
# ═══════════════════════════════════════════════════════════════════════════

@csrf_exempt
def api_flutter_admin_dashboard(request):
    """
    Admin dashboard:
    - SuperAdmin sees ALL users
    - Admin sees only 'user' role accounts
    Mirrors accounts/views.py admin_dashboard_view logic
    """
    user_info, error = _flutter_auth(request)
    if error:
        return error
    if not _check_role(user_info, 'admin'):
        return JsonResponse({'success': False, 'error': 'Admin access required'}, status=403)

    try:
        is_superadmin = _check_role(user_info, 'superadmin')

        # User list — same logic as accounts/views.py
        if is_superadmin:
            all_users = User.objects.all()
        else:
            # Admin sees only 'user' role
            all_users = User.objects.filter(profile__role=Role.USER)

        search = request.GET.get('search', '')
        if search:
            from django.db.models import Q
            all_users = all_users.filter(
                Q(username__icontains=search) | Q(email__icontains=search)
            )

        users = [_user_to_dict(u) for u in all_users.order_by('-date_joined')]

        # Counts
        total_users = User.objects.count()
        admins_count = Profile.objects.filter(role=Role.ADMIN).count()
        superadmins_count = Profile.objects.filter(role=Role.SUPERADMIN).count()
        users_count = Profile.objects.filter(role=Role.USER).count()

        # System stats
        total_stocks = Stock.objects.count()
        active_stocks = Stock.objects.filter(is_active=True).count()
        total_predictions = StockPrediction.objects.count()
        today_predictions = StockPrediction.objects.filter(prediction_date=datetime.now().date()).count()
        total_price_records = PriceHistory.objects.count()
        total_accuracy = PredictionAccuracy.objects.count()
        correct_predictions = PredictionAccuracy.objects.filter(is_correct=True).count()
        avg_accuracy = round(correct_predictions / total_accuracy * 100, 1) if total_accuracy > 0 else 0
        avg_error = PredictionAccuracy.objects.aggregate(avg=Avg('error_pct'))['avg'] or 0

        # Stock summary
        stock_summary = []
        for stock in Stock.objects.all():
            pred_count = StockPrediction.objects.filter(stock=stock).count()
            latest = StockPrediction.objects.filter(stock=stock).order_by('-prediction_date').first()
            acc = PredictionAccuracy.objects.filter(stock=stock)
            acc_total = acc.count()
            acc_correct = acc.filter(is_correct=True).count()
            stock_summary.append({
                'symbol': stock.symbol, 'name': stock.name, 'sector': stock.sector,
                'is_active': stock.is_active, 'prediction_count': pred_count,
                'latest_prediction': str(latest.prediction_date) if latest else None,
                'latest_direction': latest.direction if latest else None,
                'accuracy_total': acc_total, 'accuracy_correct': acc_correct,
                'accuracy_pct': round(acc_correct / acc_total * 100, 1) if acc_total > 0 else 0,
            })

        # Deletion requests — same logic as accounts/views.py
        if is_superadmin:
            deletion_requests = DeletionRequest.objects.filter(is_rejected=False)
        else:
            deletion_requests = DeletionRequest.objects.filter(
                is_rejected=False, user__profile__role=Role.USER
            )

        deletion_list = [{
            'id': dr.id,
            'user': _user_to_dict(dr.user),
            'requested_at': str(dr.requested_at),
            'is_approved': dr.is_approved,
            'is_rejected': dr.is_rejected,
        } for dr in deletion_requests]

        return JsonResponse({
            'success': True,
            'current_user': user_info,
            'is_superadmin': is_superadmin,
            'system_stats': {
                'total_users': total_users, 'users_count': users_count,
                'admins_count': admins_count, 'superadmins_count': superadmins_count,
                'active_stocks': active_stocks, 'total_stocks': total_stocks,
                'total_predictions': total_predictions, 'today_predictions': today_predictions,
                'total_price_records': total_price_records,
                'total_accuracy_records': total_accuracy,
                'correct_predictions': correct_predictions,
                'overall_accuracy': avg_accuracy,
                'avg_error_pct': round(float(avg_error), 2),
            },
            'stock_summary': stock_summary,
            'users': users,
            'deletion_requests': deletion_list,
        })
    except Exception as e:
        return JsonResponse({'success': False, 'error': str(e)}, status=500)


# ═══════════════════════════════════════════════════════════════════════════
# ADMIN USER MANAGEMENT — Mirrors accounts/views.py permissions exactly
# ═══════════════════════════════════════════════════════════════════════════

@csrf_exempt
def api_flutter_admin_create_user(request):
    """
    Create user:
    - Admin can create 'user' role only
    - SuperAdmin can create 'user' + 'admin' roles
    Mirrors accounts/views.py user_create_view
    """
    if request.method != 'POST':
        return JsonResponse({'error': 'POST required'}, status=405)

    user_info, error = _flutter_auth(request)
    if error:
        return error
    if not _check_role(user_info, 'admin'):
        return JsonResponse({'success': False, 'error': 'Admin access required'}, status=403)

    try:
        data = json.loads(request.body)
        username = data.get('username', '').strip()
        password = data.get('password', '').strip()
        email = data.get('email', '').strip()
        first_name = data.get('first_name', '').strip()
        last_name = data.get('last_name', '').strip()
        role = data.get('role', 'user')

        if not username or not password:
            return JsonResponse({'success': False, 'error': 'Username and password required'}, status=400)

        if User.objects.filter(username=username).exists():
            return JsonResponse({'success': False, 'error': 'Username already exists'}, status=400)

        # Role validation — same as accounts/views.py
        if role == 'superadmin':
            return JsonResponse({'success': False, 'error': 'Cannot create superadmin via this endpoint'}, status=403)

        if role == 'admin' and not _check_role(user_info, 'superadmin'):
            return JsonResponse({'success': False, 'error': 'Only superadmin can create admin users'}, status=403)

        if role not in Role.values:
            role = 'user'

        user = User.objects.create_user(
            username=username, password=password,
            email=email, first_name=first_name, last_name=last_name,
        )
        # Profile auto-created by signal, update role
        user.profile.role = role
        user.profile.save()

        return JsonResponse({
            'success': True,
            'message': f'User {username} created with role {role}',
            'user': _user_to_dict(user),
        })
    except Exception as e:
        return JsonResponse({'success': False, 'error': str(e)}, status=500)


@csrf_exempt
def api_flutter_admin_delete_user(request, user_id):
    """
    Delete user:
    - Cannot delete self
    - Admin cannot delete superadmin or other admins
    - SuperAdmin can delete anyone except self
    Mirrors accounts/views.py user_delete_view
    """
    if request.method != 'POST':
        return JsonResponse({'error': 'POST required'}, status=405)

    user_info, error = _flutter_auth(request)
    if error:
        return error
    if not _check_role(user_info, 'admin'):
        return JsonResponse({'success': False, 'error': 'Admin access required'}, status=403)

    try:
        target_user = User.objects.get(id=user_id)

        # Cannot delete self
        if target_user.username == user_info.get('username', ''):
            return JsonResponse({'success': False, 'error': 'Cannot delete your own account'}, status=403)

        target_role = target_user.profile.role

        # Admin cannot delete admins or superadmins
        if not _check_role(user_info, 'superadmin'):
            if target_role in [Role.ADMIN, Role.SUPERADMIN]:
                return JsonResponse({'success': False, 'error': 'Cannot delete admin/superadmin users'}, status=403)

        name = target_user.username
        target_user.delete()
        return JsonResponse({'success': True, 'message': f'{name} deleted'})

    except User.DoesNotExist:
        return JsonResponse({'success': False, 'error': 'User not found'}, status=404)


@csrf_exempt
def api_flutter_admin_update_role(request, user_id):
    """
    Update user role — SUPERADMIN ONLY
    Cannot change own role.
    Mirrors accounts/views.py user_update_role_view
    """
    if request.method != 'POST':
        return JsonResponse({'error': 'POST required'}, status=405)

    user_info, error = _flutter_auth(request)
    if error:
        return error
    if not _check_role(user_info, 'superadmin'):
        return JsonResponse({'success': False, 'error': 'SuperAdmin access required'}, status=403)

    try:
        data = json.loads(request.body)
        new_role = data.get('role', '')

        if new_role not in Role.values:
            return JsonResponse({'success': False, 'error': f'Invalid role. Choose: {", ".join(Role.values)}'}, status=400)

        target_user = User.objects.get(id=user_id)

        if target_user.username == user_info.get('username', ''):
            return JsonResponse({'success': False, 'error': 'Cannot change your own role'}, status=403)

        target_user.profile.role = new_role
        target_user.profile.save()

        # Sync Django staff/superuser flags
        if new_role == Role.SUPERADMIN:
            target_user.is_superuser = True
            target_user.is_staff = True
        elif new_role == Role.ADMIN:
            target_user.is_superuser = False
            target_user.is_staff = True
        else:
            target_user.is_superuser = False
            target_user.is_staff = False
        target_user.save()

        return JsonResponse({
            'success': True,
            'message': f'{target_user.username} role changed to {new_role}',
            'user': _user_to_dict(target_user),
        })
    except User.DoesNotExist:
        return JsonResponse({'success': False, 'error': 'User not found'}, status=404)


@csrf_exempt
def api_flutter_admin_update_user(request, user_id):
    """
    Admin edit user profile:
    - Admin can only edit 'user' role accounts
    - SuperAdmin can edit anyone
    Mirrors accounts/views.py admin_user_update_view
    """
    if request.method != 'POST':
        return JsonResponse({'error': 'POST required'}, status=405)

    user_info, error = _flutter_auth(request)
    if error:
        return error
    if not _check_role(user_info, 'admin'):
        return JsonResponse({'success': False, 'error': 'Admin access required'}, status=403)

    try:
        data = json.loads(request.body)
        target_user = User.objects.get(id=user_id)

        # Admin can only edit 'user' role
        if not _check_role(user_info, 'superadmin') and target_user.profile.role != Role.USER:
            return JsonResponse({'success': False, 'error': 'Can only edit user role accounts'}, status=403)

        if 'first_name' in data:
            target_user.first_name = data['first_name']
        if 'last_name' in data:
            target_user.last_name = data['last_name']
        if 'email' in data:
            email = data['email']
            if User.objects.filter(email=email).exclude(pk=target_user.pk).exists():
                return JsonResponse({'success': False, 'error': 'Email already in use'}, status=400)
            target_user.email = email
        if 'username' in data and data['username'].strip():
            new_username = data['username'].strip()
            if User.objects.filter(username=new_username).exclude(pk=target_user.pk).exists():
                return JsonResponse({'success': False, 'error': 'Username already taken'}, status=400)
            target_user.username = new_username

        target_user.save()
        return JsonResponse({'success': True, 'message': 'User updated', 'user': _user_to_dict(target_user)})

    except User.DoesNotExist:
        return JsonResponse({'success': False, 'error': 'User not found'}, status=404)
    except Exception as e:
        return JsonResponse({'success': False, 'error': str(e)}, status=500)


@csrf_exempt
def api_flutter_admin_user_password(request, user_id):
    """
    Admin reset user password (no old password needed):
    - Admin can only reset 'user' role passwords
    - SuperAdmin can reset anyone's
    Mirrors accounts/views.py admin_user_password_change_view
    """
    if request.method != 'POST':
        return JsonResponse({'error': 'POST required'}, status=405)

    user_info, error = _flutter_auth(request)
    if error:
        return error
    if not _check_role(user_info, 'admin'):
        return JsonResponse({'success': False, 'error': 'Admin access required'}, status=403)

    try:
        data = json.loads(request.body)
        new_password = data.get('new_password', '')

        if len(new_password) < 6:
            return JsonResponse({'success': False, 'error': 'Password must be 6+ characters'}, status=400)

        target_user = User.objects.get(id=user_id)

        if not _check_role(user_info, 'superadmin') and target_user.profile.role != Role.USER:
            return JsonResponse({'success': False, 'error': 'Can only reset user passwords'}, status=403)

        target_user.set_password(new_password)
        target_user.save()
        return JsonResponse({'success': True, 'message': f'Password reset for {target_user.username}'})

    except User.DoesNotExist:
        return JsonResponse({'success': False, 'error': 'User not found'}, status=404)


# ═══════════════════════════════════════════════════════════════════════════
# ADMIN DELETION REQUESTS
# ═══════════════════════════════════════════════════════════════════════════

@csrf_exempt
def api_flutter_admin_approve_deletion(request, request_id):
    """
    Approve deletion request:
    - Admin can approve 'user' role only
    - SuperAdmin can approve 'admin' role too
    Mirrors accounts/views.py approve_deletion_view
    """
    if request.method != 'POST':
        return JsonResponse({'error': 'POST required'}, status=405)

    user_info, error = _flutter_auth(request)
    if error:
        return error
    if not _check_role(user_info, 'admin'):
        return JsonResponse({'success': False, 'error': 'Admin access required'}, status=403)

    try:
        dr = DeletionRequest.objects.get(id=request_id)
        target_role = dr.user.profile.role

        # Admin can only approve 'user' role deletions
        if not _check_role(user_info, 'superadmin') and target_role != Role.USER:
            return JsonResponse({'success': False, 'error': 'Can only approve user deletions'}, status=403)

        username = dr.user.username
        dr.user.delete()  # This cascades and deletes everything
        return JsonResponse({'success': True, 'message': f'{username} account deleted'})

    except DeletionRequest.DoesNotExist:
        return JsonResponse({'success': False, 'error': 'Request not found'}, status=404)


@csrf_exempt
def api_flutter_admin_reject_deletion(request, request_id):
    """Reject deletion request — soft reject"""
    if request.method != 'POST':
        return JsonResponse({'error': 'POST required'}, status=405)

    user_info, error = _flutter_auth(request)
    if error:
        return error
    if not _check_role(user_info, 'admin'):
        return JsonResponse({'success': False, 'error': 'Admin access required'}, status=403)

    try:
        dr = DeletionRequest.objects.get(id=request_id)
        dr.is_rejected = True
        dr.save()
        return JsonResponse({'success': True, 'message': f'Deletion request for {dr.user.username} rejected'})
    except DeletionRequest.DoesNotExist:
        return JsonResponse({'success': False, 'error': 'Request not found'}, status=404)


# ═══════════════════════════════════════════════════════════════════════════
# ADMIN STOCK + SYSTEM
# ═══════════════════════════════════════════════════════════════════════════

@csrf_exempt
def api_flutter_admin_toggle_stock(request, symbol):
    """Toggle stock active — admin+"""
    user_info, error = _flutter_auth(request)
    if error:
        return error
    if not _check_role(user_info, 'admin'):
        return JsonResponse({'success': False, 'error': 'Admin access required'}, status=403)

    if request.method != 'POST':
        return JsonResponse({'error': 'POST required'}, status=405)

    try:
        stock = Stock.objects.get(symbol=symbol.upper())
        stock.is_active = not stock.is_active
        stock.save()
        return JsonResponse({
            'success': True, 'symbol': stock.symbol, 'is_active': stock.is_active,
            'message': f'{stock.symbol} {"activated" if stock.is_active else "deactivated"}',
        })
    except Stock.DoesNotExist:
        return JsonResponse({'error': 'Stock not found'}, status=404)


@csrf_exempt
def api_flutter_admin_clear_predictions(request, symbol):
    """Clear predictions — admin+"""
    user_info, error = _flutter_auth(request)
    if error:
        return error
    if not _check_role(user_info, 'admin'):
        return JsonResponse({'success': False, 'error': 'Admin access required'}, status=403)

    if request.method != 'POST':
        return JsonResponse({'error': 'POST required'}, status=405)

    try:
        stock = Stock.objects.get(symbol=symbol.upper())
        count = StockPrediction.objects.filter(stock=stock).count()
        StockPrediction.objects.filter(stock=stock).delete()
        return JsonResponse({'success': True, 'message': f'Cleared {count} predictions for {symbol}'})
    except Stock.DoesNotExist:
        return JsonResponse({'error': 'Stock not found'}, status=404)


@csrf_exempt
def api_flutter_admin_generate_token(request):
    """Generate API token — SUPERADMIN only"""
    user_info, error = _flutter_auth(request)
    if error:
        return error
    if not _check_role(user_info, 'superadmin'):
        return JsonResponse({'success': False, 'error': 'SuperAdmin access required'}, status=403)

    token = secrets.token_hex(32)
    return JsonResponse({'success': True, 'token': token, 'message': 'Set as API_TOKEN env variable'})


@csrf_exempt
def api_flutter_admin_system_logs(request):
    """System logs — admin+"""
    user_info, error = _flutter_auth(request)
    if error:
        return error
    if not _check_role(user_info, 'admin'):
        return JsonResponse({'success': False, 'error': 'Admin access required'}, status=403)

    try:
        cutoff = datetime.now() - timedelta(days=7)
        logs = []

        for p in StockPrediction.objects.filter(created_at__gte=cutoff).order_by('-created_at')[:20]:
            logs.append({
                'type': 'prediction', 'timestamp': str(p.created_at),
                'message': f'{p.stock.symbol}: {p.direction} ₹{p.mmganhpa_price:.2f} ({p.mmganhpa_return_pct:+.2f}%)',
                'stock': p.stock.symbol, 'direction': p.direction,
            })

        for a in PredictionAccuracy.objects.filter(date__gte=cutoff.date()).order_by('-date')[:20]:
            logs.append({
                'type': 'accuracy', 'timestamp': str(a.date),
                'message': f'{a.stock.symbol}: {"✅" if a.is_correct else "❌"} (pred {a.predicted_direction}, actual {a.actual_direction})',
                'stock': a.stock.symbol, 'is_correct': a.is_correct,
            })

        logs.sort(key=lambda x: x['timestamp'], reverse=True)
        return JsonResponse({'success': True, 'logs': logs[:30]})
    except Exception as e:
        return JsonResponse({'success': False, 'logs': [], 'error': str(e)})


def _get_flutter_market_status():
    """Market status helper"""
    try:
        import pytz
        ist = pytz.timezone('Asia/Kolkata')
        now = datetime.now(ist)
        is_weekday = now.weekday() < 5
        h, m = now.hour, now.minute
        is_open = is_weekday and ((h == 9 and m >= 15) or (10 <= h <= 14) or (h == 15 and m <= 30))
        if not is_weekday:
            st = 'Weekend — Market Closed'
        elif h < 9 or (h == 9 and m < 15):
            st = 'Pre-Market — Opens 9:15 AM'
        elif is_open:
            st = 'Market Open'
        else:
            st = 'Market Closed'
        return {'is_open': is_open, 'status_text': st}
    except Exception:
        return {'is_open': False, 'status_text': 'Market Closed'}


# ═══════════════════════════════════════════════════════════════════════════
# FLUTTER: REFRESH + PREDICT — Separate endpoints for Flutter
# ═══════════════════════════════════════════════════════════════════════════

@csrf_exempt
def api_flutter_refresh(request, symbol):
    """Flutter: Refresh prediction — ADMIN/SUPERADMIN ONLY"""
    user_info, error = _flutter_auth(request)
    if error:
        return error

    # Only admin/superadmin can run predictions
    if not _check_role(user_info, 'admin'):
        return JsonResponse({
            'success': False,
            'error': 'Only admins can run predictions',
        }, status=403)

    if request.method not in ['POST', 'GET']:
        return JsonResponse({'error': 'GET or POST required'}, status=405)

    symbol = symbol.upper()
    if symbol not in settings.STOCK_CONFIG:
        return JsonResponse({'error': f'Stock {symbol} not found'}, status=404)

    try:
        import threading

        def _run_prediction():
            try:
                from predictions.engine import PredictionEngine
                engine = PredictionEngine()
                result = engine.predict(symbol)

                if result and 'error' not in result:
                    stock_obj, _ = Stock.objects.get_or_create(
                        symbol=symbol,
                        defaults={
                            'ticker': settings.STOCK_CONFIG[symbol]['ticker'],
                            'name': settings.STOCK_CONFIG[symbol]['name'],
                            'sector': settings.STOCK_CONFIG[symbol]['sector'],
                            'color': settings.STOCK_CONFIG[symbol].get('color', '#1A73E8'),
                        }
                    )

                    # Fix: data_date — use prediction_date if missing
                    pred_date = result.get('prediction_date', datetime.now().date())
                    data_date = result.get('data_date') or pred_date

                    StockPrediction.objects.update_or_create(
                        stock=stock_obj,
                        prediction_date=pred_date,
                        defaults={
                            'data_date': data_date,
                            'today_close': result.get('today_close', 0),
                            'mmhpa_price': result.get('mmhpa_price', 0),
                            'mmhpa_return_pct': result.get('mmhpa_return_pct', 0),
                            'ganhpa_price': result.get('ganhpa_price', 0),
                            'ganhpa_return_pct': result.get('ganhpa_return_pct', 0),
                            'mmganhpa_price': result.get('mmganhpa_price', 0),
                            'mmganhpa_return_pct': result.get('mmganhpa_return_pct', 0),
                            'direction': result.get('direction', 'FLAT'),
                            'confidence': result.get('confidence', 'LOW'),
                            'ci_low': result.get('ci_low', 0),
                            'ci_high': result.get('ci_high', 0),
                            'hist_std': result.get('hist_std', 0),
                            'mmhpa_calib_scale': result.get('mmhpa_calib_scale', 1),
                            'ganhpa_calib_scale': result.get('ganhpa_calib_scale', 1),
                            'mmganhpa_calib_scale': result.get('mmganhpa_calib_scale', 1),
                            'mmhpa_5d_accuracy': result.get('mmhpa_5d_accuracy'),
                            'ganhpa_5d_accuracy': result.get('ganhpa_5d_accuracy'),
                            'mmganhpa_5d_accuracy': result.get('mmganhpa_5d_accuracy'),
                            'mmhpa_raw_return': result.get('mmhpa_raw_return', 0),
                            'ganhpa_raw_return': result.get('ganhpa_raw_return', 0),
                            'mmganhpa_raw_return': result.get('mmganhpa_raw_return', 0),
                        }
                    )
            except Exception as e:
                import logging
                logging.getLogger('predictions').error(f'Flutter refresh {symbol}: {e}')

        thread = threading.Thread(target=_run_prediction, daemon=True)
        thread.start()

        return JsonResponse({
            'success': True,
            'message': f'Prediction started for {symbol}',
            'symbol': symbol,
        })

    except Exception as e:
        return JsonResponse({'success': False, 'error': str(e)}, status=500)


@csrf_exempt
def api_flutter_predict(request, symbol):
    """Flutter: Run prediction sync — ADMIN/SUPERADMIN ONLY"""
    user_info, error = _flutter_auth(request)
    if error:
        return error

    if not _check_role(user_info, 'admin'):
        return JsonResponse({'success': False, 'error': 'Only admins can run predictions'}, status=403)

    if request.method not in ['POST', 'GET']:
        return JsonResponse({'error': 'GET or POST required'}, status=405)

    symbol = symbol.upper()
    if symbol not in settings.STOCK_CONFIG:
        return JsonResponse({'error': f'Stock {symbol} not found'}, status=404)

    try:
        from predictions.engine import PredictionEngine
        engine = PredictionEngine()
        result = engine.predict(symbol)

        if result and 'error' not in result:
            stock_obj, _ = Stock.objects.get_or_create(
                symbol=symbol,
                defaults={
                    'ticker': settings.STOCK_CONFIG[symbol]['ticker'],
                    'name': settings.STOCK_CONFIG[symbol]['name'],
                    'sector': settings.STOCK_CONFIG[symbol]['sector'],
                    'color': settings.STOCK_CONFIG[symbol].get('color', '#1A73E8'),
                }
            )

            pred_date = result.get('prediction_date', datetime.now().date())
            data_date = result.get('data_date') or pred_date

            StockPrediction.objects.update_or_create(
                stock=stock_obj,
                prediction_date=pred_date,
                defaults={
                    'data_date': data_date,
                    'today_close': result.get('today_close', 0),
                    'mmhpa_price': result.get('mmhpa_price', 0),
                    'mmhpa_return_pct': result.get('mmhpa_return_pct', 0),
                    'ganhpa_price': result.get('ganhpa_price', 0),
                    'ganhpa_return_pct': result.get('ganhpa_return_pct', 0),
                    'mmganhpa_price': result.get('mmganhpa_price', 0),
                    'mmganhpa_return_pct': result.get('mmganhpa_return_pct', 0),
                    'direction': result.get('direction', 'FLAT'),
                    'confidence': result.get('confidence', 'LOW'),
                    'ci_low': result.get('ci_low', 0),
                    'ci_high': result.get('ci_high', 0),
                    'hist_std': result.get('hist_std', 0),
                    'mmhpa_calib_scale': result.get('mmhpa_calib_scale', 1),
                    'ganhpa_calib_scale': result.get('ganhpa_calib_scale', 1),
                    'mmganhpa_calib_scale': result.get('mmganhpa_calib_scale', 1),
                    'mmhpa_5d_accuracy': result.get('mmhpa_5d_accuracy'),
                    'ganhpa_5d_accuracy': result.get('ganhpa_5d_accuracy'),
                    'mmganhpa_5d_accuracy': result.get('mmganhpa_5d_accuracy'),
                    'mmhpa_raw_return': result.get('mmhpa_raw_return', 0),
                    'ganhpa_raw_return': result.get('ganhpa_raw_return', 0),
                    'mmganhpa_raw_return': result.get('mmganhpa_raw_return', 0),
                }
            )

            return JsonResponse({
                'success': True,
                'symbol': symbol,
                'prediction': {
                    'prediction_date': str(pred_date),
                    'today_close': result.get('today_close', 0),
                    'mmganhpa_price': result.get('mmganhpa_price', 0),
                    'mmganhpa_return_pct': result.get('mmganhpa_return_pct', 0),
                    'direction': result.get('direction', 'FLAT'),
                    'confidence': result.get('confidence', 'LOW'),
                },
            })
        else:
            return JsonResponse({
                'success': False,
                'error': result.get('error', 'Prediction failed') if result else 'No result',
            }, status=500)

    except Exception as e:
        return JsonResponse({'success': False, 'error': str(e)}, status=500)


@csrf_exempt
def api_flutter_predict_all(request):
    """Flutter: Predict ALL stocks — ADMIN/SUPERADMIN ONLY"""
    user_info, error = _flutter_auth(request)
    if error:
        return error

    if not _check_role(user_info, 'admin'):
        return JsonResponse({'success': False, 'error': 'Only admins can run predictions'}, status=403)

    if request.method not in ['POST', 'GET']:
        return JsonResponse({'error': 'GET or POST required'}, status=405)

    try:
        import threading
        from django.core.cache import cache

        stock_list = list(settings.STOCK_CONFIG.keys())

        cache.set('flutter_predict_status', {
            'is_running': True,
            'current': '',
            'completed': 0,
            'total': len(stock_list),
            'results': [],
        }, timeout=600)

        def _run_all():
            try:
                from predictions.engine import PredictionEngine
                engine = PredictionEngine()
                results = []

                for i, sym in enumerate(stock_list):
                    cache.set('flutter_predict_status', {
                        'is_running': True,
                        'current': sym,
                        'completed': i,
                        'total': len(stock_list),
                        'results': results,
                    }, timeout=600)

                    try:
                        result = engine.predict(sym)
                        if result and 'error' not in result:
                            stock_obj, _ = Stock.objects.get_or_create(
                                symbol=sym,
                                defaults={
                                    'ticker': settings.STOCK_CONFIG[sym]['ticker'],
                                    'name': settings.STOCK_CONFIG[sym]['name'],
                                    'sector': settings.STOCK_CONFIG[sym]['sector'],
                                    'color': settings.STOCK_CONFIG[sym].get('color', '#1A73E8'),
                                }
                            )

                            pred_date = result.get('prediction_date', datetime.now().date())
                            data_date = result.get('data_date') or pred_date

                            StockPrediction.objects.update_or_create(
                                stock=stock_obj,
                                prediction_date=pred_date,
                                defaults={
                                    'data_date': data_date,
                                    'today_close': result.get('today_close', 0),
                                    'mmhpa_price': result.get('mmhpa_price', 0),
                                    'mmhpa_return_pct': result.get('mmhpa_return_pct', 0),
                                    'ganhpa_price': result.get('ganhpa_price', 0),
                                    'ganhpa_return_pct': result.get('ganhpa_return_pct', 0),
                                    'mmganhpa_price': result.get('mmganhpa_price', 0),
                                    'mmganhpa_return_pct': result.get('mmganhpa_return_pct', 0),
                                    'direction': result.get('direction', 'FLAT'),
                                    'confidence': result.get('confidence', 'LOW'),
                                    'ci_low': result.get('ci_low', 0),
                                    'ci_high': result.get('ci_high', 0),
                                    'hist_std': result.get('hist_std', 0),
                                    'mmhpa_calib_scale': result.get('mmhpa_calib_scale', 1),
                                    'ganhpa_calib_scale': result.get('ganhpa_calib_scale', 1),
                                    'mmganhpa_calib_scale': result.get('mmganhpa_calib_scale', 1),
                                    'mmhpa_5d_accuracy': result.get('mmhpa_5d_accuracy'),
                                    'ganhpa_5d_accuracy': result.get('ganhpa_5d_accuracy'),
                                    'mmganhpa_5d_accuracy': result.get('mmganhpa_5d_accuracy'),
                                    'mmhpa_raw_return': result.get('mmhpa_raw_return', 0),
                                    'ganhpa_raw_return': result.get('ganhpa_raw_return', 0),
                                    'mmganhpa_raw_return': result.get('mmganhpa_raw_return', 0),
                                }
                            )
                            results.append(f'{sym}: ✅ {result.get("direction", "?")}')
                        else:
                            results.append(f'{sym}: ❌ Failed')
                    except Exception as e:
                        results.append(f'{sym}: ❌ {str(e)[:50]}')

                cache.set('flutter_predict_status', {
                    'is_running': False,
                    'current': '',
                    'completed': len(stock_list),
                    'total': len(stock_list),
                    'results': results,
                }, timeout=600)

            except Exception as e:
                cache.set('flutter_predict_status', {
                    'is_running': False, 'current': '', 'completed': 0,
                    'total': 0, 'results': [f'Error: {str(e)}'],
                }, timeout=600)

        thread = threading.Thread(target=_run_all, daemon=True)
        thread.start()

        return JsonResponse({
            'success': True,
            'message': f'Started predictions for {len(stock_list)} stocks',
            'total': len(stock_list),
        })

    except Exception as e:
        return JsonResponse({'success': False, 'error': str(e)}, status=500)


@csrf_exempt
def api_flutter_predict_status(request):
    """Flutter: Check prediction progress"""
    user_info, error = _flutter_auth(request)
    if error:
        return error

    from django.core.cache import cache
    status = cache.get('flutter_predict_status', {
        'is_running': False,
        'current': '',
        'completed': 0,
        'total': 0,
        'results': [],
    })

    return JsonResponse(status)