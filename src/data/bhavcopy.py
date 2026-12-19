"""NSE Bhavcopy and UDiFF ingestion module.

Handles:
1. Downloading and parsing official NSE sec_bhavdata_full (OHLCV + delivery %).
2. Strict internal DATE1 validation against requested trading date (rejecting stale holiday files).
3. Joining with UDiFF Bhavcopy (TckrSymb, SctySrs, ISIN) to map authoritative ISINs.
4. Parallel split/bonus-adjusted yfinance (.NS) loader strictly for offline historical backtesting.
"""

from __future__ import annotations

import io
import zipfile
from datetime import date, datetime
from pathlib import Path

import httpx
import pandas as pd
import structlog

logger = structlog.get_logger(__name__)

NSE_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.nseindia.com/",
}

SEC_BHAVDATA_URL = "https://nsearchives.nseindia.com/products/content/sec_bhavdata_full_{ddmmyyyy}.csv"
UDIFF_BHAVDATA_URL = "https://nsearchives.nseindia.com/content/cm/BhavCopy_NSE_CM_0_0_0_{yyyymmdd}_F_0000.csv"
UDIFF_BHAVDATA_ZIP_URL = f"{UDIFF_BHAVDATA_URL}.zip"


class BhavcopyDateMismatchError(ValueError):
    """Raised when the internal DATE1 in NSE Bhavcopy does not match the requested date."""


def _is_html_response(text: str, content_type: str = "") -> bool:
    """Detect HTML/WAF error pages returned with HTTP 200 instead of CSV."""
    if "html" in content_type.lower():
        return True
    prefix = text.lstrip("\ufeff \t\r\n")[:64].lower()
    return prefix.startswith(("<!doctype", "<html", "<head", "<script"))


def normalize_date(target_date: date | datetime | str) -> date:
    """Normalize input date string, datetime, or date object into a date instance."""
    if isinstance(target_date, datetime):
        return target_date.date()
    if isinstance(target_date, date):
        return target_date
    clean_str = target_date.strip()
    for fmt in ("%Y-%m-%d", "%d-%m-%Y", "%d%m%Y", "%d-%b-%Y", "%d-%b-%y"):
        try:
            return datetime.strptime(clean_str, fmt).date()
        except ValueError:
            continue
    raise ValueError(f"Unable to parse date string: {target_date}")


def parse_bhavcopy_csv(
    csv_content: str | io.StringIO,
    requested_date: date | datetime | str,
    series: tuple[str, ...] | list[str] | set[str] | None = ("EQ",),
) -> pd.DataFrame:
    """Parse sec_bhavdata_full CSV content and validate DATE1 across all rows.

    Args:
        csv_content: Raw CSV string or text stream.
        requested_date: Expected trading date.
        series: Allowed series values (defaults to ``("EQ",)``). Pass ``None`` to keep all.

    Returns:
        pd.DataFrame with standardized uppercase column names and validated DATE1.

    Raises:
        BhavcopyDateMismatchError: If any internal DATE1 does not match requested date.
    """
    req_d = normalize_date(requested_date)
    if isinstance(csv_content, str):
        if not csv_content.strip():
            raise ValueError("sec_bhavdata_full CSV is empty")
        if _is_html_response(csv_content):
            raise ValueError("Received HTML/WAF response instead of Bhavcopy CSV")
        stream = io.StringIO(csv_content)
    else:
        if hasattr(csv_content, "getvalue"):
            raw_text = csv_content.getvalue()
            if not raw_text.strip():
                raise ValueError("sec_bhavdata_full CSV is empty")
            if _is_html_response(raw_text):
                raise ValueError("Received HTML/WAF response instead of Bhavcopy CSV")
        stream = csv_content

    try:
        df = pd.read_csv(stream, skipinitialspace=True)
    except pd.errors.EmptyDataError as exc:
        raise ValueError("sec_bhavdata_full CSV is empty") from exc

    df.columns = [c.strip().upper() for c in df.columns]

    if "DATE1" not in df.columns:
        raise ValueError("Missing DATE1 column in sec_bhavdata_full CSV")

    if df.empty:
        raise ValueError("sec_bhavdata_full CSV is empty")

    # Validate internal DATE1 across all non-null rows in the DataFrame
    raw_dates = df["DATE1"].dropna().astype(str).str.strip()
    raw_dates = raw_dates[raw_dates != ""]
    if raw_dates.empty:
        raise BhavcopyDateMismatchError("Bhavcopy DATE1 column contains no valid date values")

    for first_date_val in raw_dates.unique():
        try:
            internal_date = normalize_date(str(first_date_val))
        except ValueError as exc:
            raise BhavcopyDateMismatchError(f"Cannot parse internal DATE1: {first_date_val}") from exc

        if internal_date != req_d:
            msg = (
                f"Bhavcopy DATE1 mismatch: internal date '{internal_date}' "
                f"does not match requested trading date '{req_d}'"
            )
            logger.error("bhavcopy_date_mismatch", internal=str(internal_date), requested=str(req_d))
            raise BhavcopyDateMismatchError(msg)

    # Clean numeric columns and symbol strings
    if "SYMBOL" in df.columns:
        df["SYMBOL"] = df["SYMBOL"].astype(str).str.strip().str.upper()
    if "SERIES" in df.columns:
        df["SERIES"] = df["SERIES"].astype(str).str.strip().str.upper()
        if series is not None:
            allowed_series = {s.strip().upper() for s in series}
            df = df[df["SERIES"].isin(allowed_series)].reset_index(drop=True)

    numeric_cols = [
        "PREV_CLOSE", "OPEN_PRICE", "HIGH_PRICE", "LOW_PRICE", "LAST_PRICE",
        "CLOSE_PRICE", "AVG_PRICE", "TTL_TRD_QNTY", "TURNOVER_LACS", "NO_OF_TRADES",
        "DELIV_QTY", "DELIV_PER"
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col].astype(str).str.replace(",", "").str.strip(), errors="coerce")

    return df


def parse_udiff_bhavcopy_csv(
    csv_content: str | io.StringIO,
    requested_date: date | datetime | str | None = None,
) -> pd.DataFrame:
    """Parse NSE UDiFF Bhavcopy CSV content (extracting ISIN mapping).

    Expected UDiFF format columns: TckrSymb, SctySrs, ISIN, TradDt, etc.
    """
    if isinstance(csv_content, str):
        if not csv_content.strip():
            raise ValueError("UDiFF Bhavcopy CSV is empty")
        if _is_html_response(csv_content):
            raise ValueError("Received HTML/WAF response instead of UDiFF Bhavcopy CSV")
        stream = io.StringIO(csv_content)
    else:
        if hasattr(csv_content, "getvalue"):
            raw_text = csv_content.getvalue()
            if not raw_text.strip():
                raise ValueError("UDiFF Bhavcopy CSV is empty")
            if _is_html_response(raw_text):
                raise ValueError("Received HTML/WAF response instead of UDiFF Bhavcopy CSV")
        stream = csv_content

    try:
        df = pd.read_csv(stream, skipinitialspace=True)
    except pd.errors.EmptyDataError as exc:
        raise ValueError("UDiFF Bhavcopy CSV is empty") from exc

    df.columns = [c.strip().upper() for c in df.columns]

    # Map standardized columns
    col_mapping = {
        "TCKRSYMB": "SYMBOL",
        "SCTYSRS": "SERIES",
        "ISIN": "ISIN",
    }
    rename_dict = {k: v for k, v in col_mapping.items() if k in df.columns}
    df = df.rename(columns=rename_dict)

    if requested_date is not None and "TRADDT" in df.columns and not df.empty:
        req_d = normalize_date(requested_date)
        raw_dates = df["TRADDT"].dropna().astype(str).str.strip()
        raw_dates = raw_dates[raw_dates != ""]
        if raw_dates.empty:
            raise BhavcopyDateMismatchError("UDiFF TradDt column contains no valid date values")
        for raw_val in raw_dates.unique():
            try:
                internal_date = normalize_date(str(raw_val))
            except ValueError as exc:
                raise BhavcopyDateMismatchError(f"Cannot parse UDiFF TradDt: {raw_val}") from exc
            if internal_date != req_d:
                msg = (
                    f"UDiFF TradDt mismatch: internal date '{internal_date}' "
                    f"does not match requested trading date '{req_d}'"
                )
                logger.error("udiff_date_mismatch", internal=str(internal_date), requested=str(req_d))
                raise BhavcopyDateMismatchError(msg)

    if "SYMBOL" in df.columns:
        df["SYMBOL"] = df["SYMBOL"].astype(str).str.strip().str.upper()
    if "SERIES" in df.columns:
        df["SERIES"] = df["SERIES"].astype(str).str.strip().str.upper()
    if "ISIN" in df.columns:
        df["ISIN"] = df["ISIN"].astype(str).str.strip().str.upper()

    return df


def join_bhavcopy_with_udiff(bhavcopy_df: pd.DataFrame, udiff_df: pd.DataFrame) -> pd.DataFrame:
    """Join sec_bhavdata_full with UDiFF Bhavcopy on (SYMBOL, SERIES) to map ISIN."""
    if udiff_df.empty or not {"SYMBOL", "SERIES", "ISIN"}.issubset(udiff_df.columns):
        result = bhavcopy_df.copy()
        if "ISIN" not in result.columns:
            result["ISIN"] = pd.NA
        return result
    udiff_subset = udiff_df[["SYMBOL", "SERIES", "ISIN"]].drop_duplicates(subset=["SYMBOL", "SERIES"])
    merged = pd.merge(bhavcopy_df, udiff_subset, on=["SYMBOL", "SERIES"], how="left")
    return merged


class BhavcopyLoader:
    """Downloader and loader for daily NSE Bhavcopy files with local caching."""

    def __init__(self, cache_dir: str | Path = "data/bhavcopy") -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def get_cache_path(self, target_date: date) -> Path:
        """Get local cache file path for a given date."""
        return self.cache_dir / f"nse_bhav_{target_date.strftime('%Y%m%d')}.parquet"

    @staticmethod
    def _extract_udiff_text(resp: httpx.Response) -> str | None:
        """Extract CSV text from a raw CSV or .csv.zip UDiFF response, rejecting HTML."""
        headers = getattr(resp, "headers", None) or {}
        content_type = headers.get("content-type", "") if hasattr(headers, "get") else ""
        url_str = str(getattr(resp, "url", ""))
        content_bytes = getattr(resp, "content", b"")

        is_zip = (
            (isinstance(content_bytes, (bytes, bytearray)) and content_bytes[:2] == b"PK")
            or ("zip" in content_type.lower())
            or url_str.lower().endswith(".zip")
        )
        if is_zip:
            if not content_bytes:
                return None
            try:
                with zipfile.ZipFile(io.BytesIO(content_bytes)) as zf:
                    names = zf.namelist()
                    if not names:
                        return None
                    csv_names = [
                        n for n in names
                        if n.lower().endswith(".csv") and not zf.getinfo(n).is_dir()
                    ]
                    if not csv_names:
                        return None
                    text = zf.read(csv_names[0]).decode("utf-8", errors="replace")
            except zipfile.BadZipFile:
                return None
            if not text.strip() or _is_html_response(text):
                return None
            return text

        text = resp.text
        if not text.strip() or _is_html_response(text, content_type):
            return None
        return text

    async def fetch_bhavcopy_content(self, target_date: date) -> str:
        """Fetch raw sec_bhavdata_full CSV from NSE archives."""
        ddmmyyyy = target_date.strftime("%d%m%Y")
        url = SEC_BHAVDATA_URL.format(ddmmyyyy=ddmmyyyy)

        async with httpx.AsyncClient(headers=NSE_HEADERS, timeout=30.0, follow_redirects=True) as client:
            resp = await client.get(url)
            if resp.status_code != 200:
                raise RuntimeError(
                    f"Failed to download Bhavcopy for {target_date}: HTTP {resp.status_code}"
                )
            headers = getattr(resp, "headers", None) or {}
            content_type = headers.get("content-type", "") if hasattr(headers, "get") else ""
            if _is_html_response(resp.text, content_type):
                raise RuntimeError(f"NSE returned HTML/WAF block page for {target_date}")
            if not resp.text.strip():
                raise RuntimeError(f"NSE returned empty Bhavcopy response for {target_date}")
            return resp.text

    async def fetch_udiff_content(self, target_date: date) -> str | None:
        """Fetch raw UDiFF Bhavcopy CSV (or .csv.zip) from NSE archives if available."""
        yyyymmdd = target_date.strftime("%Y%m%d")
        urls = (
            UDIFF_BHAVDATA_URL.format(yyyymmdd=yyyymmdd),
            UDIFF_BHAVDATA_ZIP_URL.format(yyyymmdd=yyyymmdd),
        )

        last_status: int | None = None
        async with httpx.AsyncClient(headers=NSE_HEADERS, timeout=30.0, follow_redirects=True) as client:
            for url in urls:
                resp = await client.get(url)
                last_status = resp.status_code
                if resp.status_code == 200:
                    extracted = self._extract_udiff_text(resp)
                    if extracted is not None:
                        return extracted
            logger.info("udiff_not_found_or_not_available", date=str(target_date), status=last_status)
            return None

    async def get_eod_bhavcopy(
        self,
        target_date: date | str,
        force_refresh: bool = False,
    ) -> pd.DataFrame:
        """Load EOD Bhavcopy for the specified date, utilizing local cache if available."""
        req_d = normalize_date(target_date)
        cache_path = self.get_cache_path(req_d)

        if not force_refresh and cache_path.exists():
            logger.info("loading_cached_bhavcopy", date=str(req_d), path=str(cache_path))
            return pd.read_parquet(cache_path)

        # Download raw sec_bhavdata_full
        csv_text = await self.fetch_bhavcopy_content(req_d)
        df_bhav = parse_bhavcopy_csv(csv_text, requested_date=req_d)

        # Download and join UDiFF if available
        try:
            udiff_text = await self.fetch_udiff_content(req_d)
            if udiff_text:
                df_udiff = parse_udiff_bhavcopy_csv(udiff_text, requested_date=req_d)
                df_bhav = join_bhavcopy_with_udiff(df_bhav, df_udiff)
        except Exception as e:
            logger.warning("udiff_join_skipped", error=str(e))

        # Cache locally in parquet
        try:
            df_bhav.to_parquet(cache_path, index=False)
        except Exception as e:
            logger.warning("failed_to_write_bhavcopy_cache", error=str(e))

        return df_bhav


# =====================================================================
# Parallel Offline Backtesting Historical Loader (split-adjusted yfinance)
# =====================================================================

def fetch_backtest_ohlcv(
    symbol: str,
    start_date: str | date,
    end_date: str | date | None = None,
) -> pd.DataFrame:
    """Fetch split/bonus-adjusted historical OHLCV data strictly for offline backtesting.

    WARNING: NEVER use unadjusted raw exchange feeds for multi-month backtesting
    because corporate splits/bonuses masquerade as 50%+ technical flash dips.
    """
    start_d = normalize_date(start_date)
    end_d = normalize_date(end_date) if end_date is not None else None
    if end_d is not None and end_d <= start_d:
        raise ValueError(f"end_date ({end_d}) must be after start_date ({start_d})")

    clean_sym = symbol.strip().upper()
    ticker = f"{clean_sym}.NS" if not clean_sym.endswith(".NS") and not clean_sym.endswith(".BO") else clean_sym

    try:
        import yfinance as yf
    except ImportError as e:
        raise ImportError(
            "yfinance is required for offline backtesting. Install via: pip install yfinance"
        ) from e

    logger.info("fetching_offline_backtest_data", ticker=ticker, start=str(start_d), end=str(end_d))
    data = yf.download(
        ticker,
        start=start_d.isoformat(),
        end=end_d.isoformat() if end_d else None,
        auto_adjust=True,
        progress=False,
    )

    if data.empty:
        raise ValueError(f"No historical data returned for ticker {ticker}")

    # Flatten MultiIndex/normalize columns before reset_index so DATE is guaranteed
    work = data.copy()
    if isinstance(work.columns, pd.MultiIndex):
        work.columns = [str(c[0]).strip().upper() for c in work.columns]
    else:
        work.columns = [str(c).strip().upper() for c in work.columns]

    if "DATE" not in work.columns:
        work.index.name = "DATE"
        df = work.reset_index()
    else:
        df = work.reset_index(drop=True)

    df.columns = [str(c).strip().upper() for c in df.columns]
    if "DATETIME" in df.columns and "DATE" not in df.columns:
        df = df.rename(columns={"DATETIME": "DATE"})

    rename_map = {"DATE": "DATE", "OPEN": "OPEN", "HIGH": "HIGH", "LOW": "LOW", "CLOSE": "CLOSE", "VOLUME": "VOLUME"}
    df = df.rename(columns=rename_map)

    if "CLOSE" not in df.columns:
        raise ValueError(f"Missing CLOSE column in historical data for ticker {ticker}")

    df = df.dropna(subset=["CLOSE"]).copy()
    if df.empty:
        raise ValueError(f"No valid historical data returned for ticker {ticker}")

    if "DATE" in df.columns:
        df["DATE"] = pd.to_datetime(df["DATE"])
        df = df.sort_values("DATE", ascending=True).reset_index(drop=True)

    df["SYMBOL"] = clean_sym
    return df
