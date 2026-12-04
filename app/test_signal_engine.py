from app.signal_engine import SignalEngine, print_signal


engine = SignalEngine()

# Example model output:
# prediction = 1 means SELL
# confidence = 0.68 means 68%
signal = engine.generate_signal(
    symbol="RELIANCE",
    current_price=1400.00,
    prediction=1,
    confidence=0.68,
    reason="Bearish model prediction with sufficient confidence.",
)

print_signal(signal)