"""
db.py — SQLite repository for backtesting results.

Schema overview
---------------
strategies        — registry of the three strategies
backtest_runs     — one row per run (date range, params, timestamp)
trades            — individual trade records per run
equity_curve      — daily portfolio value per run
performance_metrics — aggregate stats per run (Sharpe, CAGR, drawdown, …)

Usage
-----
    from db import DB

    db = DB()                          # opens backtesting.db in cwd
    db = DB("path/to/custom.db")

    run_id = db.insert_run(
        strategy="mean_reversion",
        start_date="2015-01-01",
        end_date="2024-12-31",
        params={"pair": ("KO", "PEP"), "z_entry": 2.0, "z_exit": 0.0},
    )

    db.insert_trades(run_id, trades_df)        # DataFrame → trades table
    db.insert_equity_curve(run_id, curve_df)  # DataFrame → equity_curve table
    db.insert_metrics(run_id, metrics_dict)   # dict   → performance_metrics table

    df = db.get_metrics()                     # all runs, all strategies
    df = db.get_equity_curves(run_id)
    df = db.get_trades(run_id)
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import (
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    create_engine,
    text,
)
from sqlalchemy.orm import DeclarativeBase, Session, relationship

# ---------------------------------------------------------------------------
# ORM base
# ---------------------------------------------------------------------------

class Base(DeclarativeBase):
    pass


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------

STRATEGY_NAMES = ("mean_reversion", "momentum_factor", "earnings_surprise")


class Strategy(Base):
    """Static registry of the three strategies."""
    __tablename__ = "strategies"

    id          = Column(Integer, primary_key=True, autoincrement=True)
    name        = Column(String(64), unique=True, nullable=False)
    description = Column(Text)

    runs = relationship("BacktestRun", back_populates="strategy_rel")


class BacktestRun(Base):
    """One row per backtest execution."""
    __tablename__ = "backtest_runs"

    id            = Column(Integer, primary_key=True, autoincrement=True)
    strategy_name = Column(String(64), ForeignKey("strategies.name"), nullable=False)
    start_date    = Column(String(10), nullable=False)   # ISO date string  YYYY-MM-DD
    end_date      = Column(String(10), nullable=False)
    params_json   = Column(Text)                         # arbitrary JSON blob
    created_at    = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    strategy_rel = relationship("Strategy", back_populates="runs")
    trades       = relationship("Trade", back_populates="run", cascade="all, delete-orphan")
    equity_curve = relationship("EquityCurve", back_populates="run", cascade="all, delete-orphan")
    metrics      = relationship("PerformanceMetric", back_populates="run",
                                cascade="all, delete-orphan", uselist=False)


class Trade(Base):
    """Individual trade records.

    Covers all three strategies:
      - mean_reversion  → symbol_long / symbol_short, z_score_entry
      - momentum_factor → symbol_long OR symbol_short, sector
      - earnings_surprise → symbol_long OR symbol_short, sue_score
    """
    __tablename__ = "trades"

    id             = Column(Integer, primary_key=True, autoincrement=True)
    run_id         = Column(Integer, ForeignKey("backtest_runs.id"), nullable=False)

    # Position identity
    symbol_long    = Column(String(16))   # long leg (or solo long)
    symbol_short   = Column(String(16))   # short leg (pairs) or None

    # Execution
    direction      = Column(String(8))    # "long" | "short" | "pair"
    entry_date     = Column(String(10))
    exit_date      = Column(String(10))
    entry_price    = Column(Float)
    exit_price     = Column(Float)
    shares         = Column(Float)

    # P&L
    gross_pnl      = Column(Float)
    net_pnl        = Column(Float)
    commission     = Column(Float, default=0.0)
    return_pct     = Column(Float)

    # Strategy-specific extras stored as JSON
    extra_json     = Column(Text)         # e.g. z_score, sue_score, sector

    run = relationship("BacktestRun", back_populates="trades")

    @property
    def extra(self) -> dict:
        return json.loads(self.extra_json) if self.extra_json else {}


class EquityCurve(Base):
    """Daily portfolio value for a backtest run."""
    __tablename__ = "equity_curve"

    id         = Column(Integer, primary_key=True, autoincrement=True)
    run_id     = Column(Integer, ForeignKey("backtest_runs.id"), nullable=False)
    date       = Column(String(10), nullable=False)   # YYYY-MM-DD
    equity     = Column(Float, nullable=False)
    cash       = Column(Float)
    positions  = Column(Float)           # mark-to-market value of open positions
    drawdown   = Column(Float)           # drawdown from peak at this date (0 to -1)

    run = relationship("BacktestRun", back_populates="equity_curve")


class PerformanceMetric(Base):
    """Aggregate statistics for a completed backtest run."""
    __tablename__ = "performance_metrics"

    id                  = Column(Integer, primary_key=True, autoincrement=True)
    run_id              = Column(Integer, ForeignKey("backtest_runs.id"),
                                 nullable=False, unique=True)

    # Returns
    total_return        = Column(Float)   # e.g. 0.42 = 42 %
    cagr                = Column(Float)
    annualised_vol      = Column(Float)
    sharpe_ratio        = Column(Float)
    sortino_ratio       = Column(Float)
    calmar_ratio        = Column(Float)

    # Drawdown
    max_drawdown        = Column(Float)   # e.g. -0.18 = -18 %
    max_drawdown_start  = Column(String(10))
    max_drawdown_end    = Column(String(10))

    # Trade stats
    num_trades          = Column(Integer)
    win_rate            = Column(Float)   # fraction, e.g. 0.55
    avg_win             = Column(Float)
    avg_loss            = Column(Float)
    profit_factor       = Column(Float)
    avg_holding_days    = Column(Float)

    # Benchmark comparison (optional)
    benchmark_return    = Column(Float)
    alpha               = Column(Float)
    beta                = Column(Float)
    information_ratio   = Column(Float)

    run = relationship("BacktestRun", back_populates="metrics")


# ---------------------------------------------------------------------------
# DB helper class
# ---------------------------------------------------------------------------

class DB:
    """Thin wrapper around the SQLite engine and session."""

    _STRATEGY_DESCRIPTIONS = {
        "mean_reversion": (
            "Pairs trading on correlated stocks (e.g. KO/PEP) using z-score signals."
        ),
        "momentum_factor": (
            "Rank universe by 12-1 month returns; long top decile / short bottom decile, "
            "rebalanced monthly."
        ),
        "earnings_surprise": (
            "Trade on SUE (standardised unexpected earnings) signal around earnings announcements."
        ),
    }

    def __init__(self, db_path: str | Path = "backtesting.db") -> None:
        url = f"sqlite:///{db_path}"
        self.engine = create_engine(url, echo=False)
        Base.metadata.create_all(self.engine)
        self._seed_strategies()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _session(self) -> Session:
        return Session(self.engine)

    def _seed_strategies(self) -> None:
        """Insert the three known strategies if they aren't there yet."""
        with self._session() as s:
            for name, desc in self._STRATEGY_DESCRIPTIONS.items():
                exists = s.query(Strategy).filter_by(name=name).first()
                if not exists:
                    s.add(Strategy(name=name, description=desc))
            s.commit()

    # ------------------------------------------------------------------
    # Runs
    # ------------------------------------------------------------------

    def insert_run(
        self,
        strategy: str,
        start_date: str,
        end_date: str,
        params: dict[str, Any] | None = None,
    ) -> int:
        """Create a backtest run record and return its integer ID."""
        if strategy not in STRATEGY_NAMES:
            raise ValueError(f"strategy must be one of {STRATEGY_NAMES}")
        with self._session() as s:
            run = BacktestRun(
                strategy_name=strategy,
                start_date=start_date,
                end_date=end_date,
                params_json=json.dumps(params or {}),
            )
            s.add(run)
            s.commit()
            s.refresh(run)
            return run.id

    def get_runs(self, strategy: str | None = None) -> pd.DataFrame:
        """Return all runs, optionally filtered by strategy name."""
        query = "SELECT * FROM backtest_runs"
        params: dict = {}
        if strategy:
            query += " WHERE strategy_name = :strategy"
            params["strategy"] = strategy
        with self.engine.connect() as conn:
            return pd.read_sql(text(query), conn, params=params)

    # ------------------------------------------------------------------
    # Trades
    # ------------------------------------------------------------------

    def insert_trades(self, run_id: int, df: pd.DataFrame) -> None:
        """Bulk-insert a DataFrame of trades.

        Expected columns (all optional except run_id which is auto-set):
            symbol_long, symbol_short, direction,
            entry_date, exit_date, entry_price, exit_price, shares,
            gross_pnl, net_pnl, commission, return_pct, extra_json
        """
        df = df.copy()
        df["run_id"] = run_id
        # Serialise any 'extra' dict column to JSON if present
        if "extra" in df.columns and "extra_json" not in df.columns:
            df["extra_json"] = df["extra"].apply(
                lambda v: json.dumps(v) if isinstance(v, dict) else v
            )
            df = df.drop(columns=["extra"])
        df.to_sql("trades", self.engine, if_exists="append", index=False,
                  method="multi", chunksize=500)

    def get_trades(self, run_id: int) -> pd.DataFrame:
        with self.engine.connect() as conn:
            return pd.read_sql(
                text("SELECT * FROM trades WHERE run_id = :rid"),
                conn, params={"rid": run_id},
            )

    # ------------------------------------------------------------------
    # Equity curve
    # ------------------------------------------------------------------

    def insert_equity_curve(self, run_id: int, df: pd.DataFrame) -> None:
        """Bulk-insert a DataFrame of daily equity values.

        Expected columns: date, equity, cash (opt), positions (opt), drawdown (opt).
        """
        df = df.copy()
        df["run_id"] = run_id
        df.to_sql("equity_curve", self.engine, if_exists="append", index=False,
                  method="multi", chunksize=500)

    def get_equity_curves(self, run_id: int) -> pd.DataFrame:
        with self.engine.connect() as conn:
            return pd.read_sql(
                text("SELECT * FROM equity_curve WHERE run_id = :rid ORDER BY date"),
                conn, params={"rid": run_id},
            )

    # ------------------------------------------------------------------
    # Performance metrics
    # ------------------------------------------------------------------

    def insert_metrics(self, run_id: int, metrics: dict[str, Any]) -> None:
        """Insert or replace aggregate metrics for a run."""
        with self._session() as s:
            # Remove existing record for this run if present
            existing = s.query(PerformanceMetric).filter_by(run_id=run_id).first()
            if existing:
                s.delete(existing)
                s.flush()
            m = PerformanceMetric(run_id=run_id, **metrics)
            s.add(m)
            s.commit()

    def get_metrics(self, strategy: str | None = None) -> pd.DataFrame:
        """Return metrics joined to run info, optionally filtered by strategy."""
        query = """
            SELECT
                r.id          AS run_id,
                r.strategy_name,
                r.start_date,
                r.end_date,
                r.params_json,
                m.*
            FROM backtest_runs r
            LEFT JOIN performance_metrics m ON m.run_id = r.id
        """
        params: dict = {}
        if strategy:
            query += " WHERE r.strategy_name = :strategy"
            params["strategy"] = strategy
        query += " ORDER BY r.id"
        with self.engine.connect() as conn:
            return pd.read_sql(text(query), conn, params=params)

    # ------------------------------------------------------------------
    # Convenience
    # ------------------------------------------------------------------

    def compare_strategies(self) -> pd.DataFrame:
        """Return a summary table comparing key metrics across all strategies."""
        cols = [
            "strategy_name", "start_date", "end_date",
            "total_return", "cagr", "sharpe_ratio", "sortino_ratio",
            "max_drawdown", "win_rate", "num_trades",
        ]
        df = self.get_metrics()
        available = [c for c in cols if c in df.columns]
        return df[available].sort_values("sharpe_ratio", ascending=False)

    def delete_run(self, run_id: int) -> None:
        """Delete a run and all its associated data (cascade)."""
        with self._session() as s:
            run = s.query(BacktestRun).get(run_id)
            if run:
                s.delete(run)
                s.commit()

    def __repr__(self) -> str:
        return f"DB(engine={self.engine.url!r})"


# ---------------------------------------------------------------------------
# Quick smoke-test (run directly: python db.py)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import tempfile, os

    with tempfile.TemporaryDirectory() as tmp:
        db_path = os.path.join(tmp, "test.db")
        db = DB(db_path)
        print("Tables created:", db.engine.dialect.get_table_names(db.engine.connect()))

        run_id = db.insert_run(
            strategy="mean_reversion",
            start_date="2015-01-01",
            end_date="2024-12-31",
            params={"pair": ["KO", "PEP"], "z_entry": 2.0, "z_exit": 0.0},
        )
        print(f"Inserted run id={run_id}")

        trades_df = pd.DataFrame([
            {
                "symbol_long": "KO", "symbol_short": "PEP", "direction": "pair",
                "entry_date": "2020-03-10", "exit_date": "2020-03-25",
                "entry_price": 48.5, "exit_price": 51.2, "shares": 100,
                "gross_pnl": 270.0, "net_pnl": 265.0, "commission": 5.0,
                "return_pct": 0.056, "extra_json": '{"z_score_entry": 2.1}',
            },
        ])
        db.insert_trades(run_id, trades_df)
        print("Trades inserted:", len(db.get_trades(run_id)))

        curve_df = pd.DataFrame({
            "date": ["2020-03-10", "2020-03-11", "2020-03-12"],
            "equity": [100_000, 100_500, 101_200],
            "drawdown": [0.0, 0.0, 0.0],
        })
        db.insert_equity_curve(run_id, curve_df)
        print("Equity curve rows:", len(db.get_equity_curves(run_id)))

        db.insert_metrics(run_id, {
            "total_return": 0.42, "cagr": 0.036, "annualised_vol": 0.11,
            "sharpe_ratio": 1.24, "sortino_ratio": 1.85, "calmar_ratio": 0.9,
            "max_drawdown": -0.18, "num_trades": 47, "win_rate": 0.57,
            "avg_win": 320.0, "avg_loss": -180.0, "profit_factor": 1.78,
            "avg_holding_days": 8.3,
        })

        summary = db.compare_strategies()
        print("\nStrategy comparison:\n", summary.to_string())
        print("\nAll good ✓")
