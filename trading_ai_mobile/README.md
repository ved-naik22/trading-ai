# Trading AI Mobile

Flutter Android dashboard for the Python AI Trading Assistant.

## Current status

This first version is **demo/paper mode**. It contains the mobile UI and sample data from the latest paper-signal run.

It does NOT:
- place Groww orders
- connect to a broker
- claim live profitability
- use automatic trading

## Run

```powershell
flutter pub get
flutter run
```

For Android:

```powershell
flutter devices
flutter run
```

## Next integration

Replace `lib/services/trading_service.dart` with HTTP calls to the Python backend.

Recommended API endpoints:

- `GET /health`
- `GET /signals`
- `GET /paper-trades`
- `GET /model-status`
- `GET /stocks`

The Python backend remains responsible for:
market data -> indicators -> model -> signal -> paper-trade engine.

The Flutter app is the phone dashboard.
