from dataclasses import dataclass
from typing import Optional


@dataclass
class TradingSignal:
    symbol: str
    signal: str
    confidence: float
    entry: float
    stop_loss: Optional[float]
    target: Optional[float]
    reason: str


class SignalEngine:
    """
    Converts the ML model prediction into a trading signal.

    Current strategy:
    - SELL only
    - Target: 0.75%
    - Stop loss: 0.50%
    """

    TARGET_PERCENT = 0.75
    STOP_PERCENT = 0.50

    def generate_signal(
        self,
        symbol: str,
        current_price: float,
        prediction: int,
        confidence: float,
        reason: str = "",
    ) -> TradingSignal:

        confidence_percent = confidence * 100

        # Current model is SELL-only.
        if prediction == 1:
            entry = current_price

            target = entry * (1 - self.TARGET_PERCENT / 100)
            stop_loss = entry * (1 + self.STOP_PERCENT / 100)

            return TradingSignal(
                symbol=symbol,
                signal="SELL",
                confidence=confidence_percent,
                entry=entry,
                stop_loss=stop_loss,
                target=target,
                reason=reason or "Model generated a SELL signal.",
            )

        return TradingSignal(
            symbol=symbol,
            signal="NO TRADE",
            confidence=confidence_percent,
            entry=current_price,
            stop_loss=None,
            target=None,
            reason=reason or "Model did not generate a valid SELL setup.",
        )


def print_signal(signal: TradingSignal):
    print()
    print("=" * 60)
    print("TRADING AI SIGNAL")
    print("=" * 60)

    print(f"Stock       : {signal.symbol}")
    print(f"Signal      : {signal.signal}")
    print(f"Confidence  : {signal.confidence:.2f}%")
    print(f"Entry       : ₹{signal.entry:.2f}")

    if signal.stop_loss is not None:
        print(f"Stop Loss   : ₹{signal.stop_loss:.2f}")

    if signal.target is not None:
        print(f"Target      : ₹{signal.target:.2f}")

    print(f"Reason      : {signal.reason}")

    print("=" * 60)