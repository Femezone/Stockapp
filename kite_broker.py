"""Zerodha Kite Connect REST API v3 client and helpers for stockapp."""

from __future__ import annotations

import hashlib
from typing import Any
from urllib.parse import parse_qs, quote_plus, urlsplit

import requests

KITE_API_BASE = "https://api.kite.trade"
KITE_LOGIN_BASE = "https://kite.trade/connect/login"
VALID_EXCHANGES = ("NSE", "BSE", "NFO", "CDS", "MCX")
VALID_PRODUCTS = ("CNC", "MIS", "NRML")
VALID_ORDER_TYPES = ("MARKET", "LIMIT", "SL", "SL-M")
VALID_VALIDITIES = ("DAY", "IOC")


class KiteAPIError(RuntimeError):
    """Raised when Zerodha Kite Connect returns an error or invalid response."""

    def __init__(self, message: str, error_type: str = "", status_code: int = 0):
        super().__init__(message)
        self.message = message
        self.error_type = error_type
        self.status_code = status_code


def ticker_to_kite_symbol(ticker: str) -> tuple[str, str]:
    """Convert a Yahoo Finance NSE/BSE ticker into a Kite (exchange, tradingsymbol) pair."""
    clean = (ticker or "").strip().upper()
    if not clean:
        raise ValueError("Ticker symbol is empty.")
    if clean.startswith("^"):
        raise ValueError(f"{clean} is a market index and cannot be traded directly as equity.")
    if clean.endswith(".NS"):
        return "NSE", clean[:-3]
    if clean.endswith(".BO"):
        return "BSE", clean[:-3]
    return "NSE", clean


def extract_request_token(raw_input: str) -> str:
    """Extract a Kite request_token from either a raw token or a full redirect URL."""
    text = (raw_input or "").strip()
    if not text:
        return ""
    if "request_token=" in text:
        parsed = urlsplit(text)
        query = parse_qs(parsed.query)
        tokens = query.get("request_token")
        if tokens and tokens[0].strip():
            return tokens[0].strip()
    return text


def kite_login_url(api_key: str) -> str:
    """Build the Kite Connect v3 login URL for generating a request_token."""
    clean_key = (api_key or "").strip()
    if not clean_key:
        raise ValueError("Kite API key is required to build the login URL.")
    return f"{KITE_LOGIN_BASE}?v=3&api_key={quote_plus(clean_key)}"


def _parse_kite_response(response: requests.Response) -> Any:
    """Validate and unwrap a Kite Connect v3 JSON response."""
    try:
        payload = response.json()
    except ValueError as exc:
        raise KiteAPIError(
            f"Kite returned a non-JSON response (HTTP {response.status_code}).",
            status_code=response.status_code,
        ) from exc

    if not isinstance(payload, dict):
        raise KiteAPIError(
            f"Unexpected Kite response format (HTTP {response.status_code}).",
            status_code=response.status_code,
        )

    if response.status_code >= 400 or payload.get("status") != "success":
        message = payload.get("message") or f"Kite request failed (HTTP {response.status_code})."
        error_type = payload.get("error_type") or ""
        raise KiteAPIError(message, error_type=error_type, status_code=response.status_code)

    return payload.get("data")


def exchange_request_token(
    api_key: str,
    api_secret: str,
    request_token: str,
    timeout: int = 15,
    base_url: str = KITE_API_BASE,
) -> dict[str, Any]:
    """Exchange a Kite request_token + api_secret for an active access_token."""
    clean_key = (api_key or "").strip()
    clean_secret = (api_secret or "").strip()
    clean_token = extract_request_token(request_token)
    if not clean_key or not clean_secret or not clean_token:
        raise ValueError("API key, API secret, and request token are all required.")

    checksum_raw = f"{clean_key}{clean_token}{clean_secret}".encode("utf-8")
    checksum = hashlib.sha256(checksum_raw).hexdigest()
    try:
        response = requests.post(
            f"{base_url.rstrip('/')}/session/token",
            headers={"X-Kite-Version": "3"},
            data={
                "api_key": clean_key,
                "request_token": clean_token,
                "checksum": checksum,
            },
            timeout=timeout,
        )
    except requests.RequestException as exc:
        raise KiteAPIError(f"Could not reach Kite session endpoint ({type(exc).__name__}).") from exc

    data = _parse_kite_response(response)
    if not isinstance(data, dict) or not data.get("access_token"):
        raise KiteAPIError("Kite session response did not include an access_token.")
    return data


class KiteClient:
    """Lightweight REST client for Zerodha Kite Connect v3."""

    def __init__(
        self,
        api_key: str,
        access_token: str,
        timeout: int = 15,
        base_url: str = KITE_API_BASE,
    ):
        clean_key = (api_key or "").strip()
        clean_token = (access_token or "").strip()
        if not clean_key or not clean_token:
            raise ValueError("Both Kite api_key and access_token are required.")
        self.api_key = clean_key
        self.access_token = clean_token
        self.timeout = timeout
        self.base_url = base_url.rstrip("/")

    def _headers(self) -> dict[str, str]:
        return {
            "X-Kite-Version": "3",
            "Authorization": f"token {self.api_key}:{self.access_token}",
        }

    def _request(
        self,
        method: str,
        path: str,
        params: dict[str, Any] | None = None,
        data: dict[str, Any] | None = None,
    ) -> Any:
        url = f"{self.base_url}{path}"
        try:
            response = requests.request(
                method=method,
                url=url,
                headers=self._headers(),
                params=params,
                data=data,
                timeout=self.timeout,
            )
        except requests.RequestException as exc:
            raise KiteAPIError(f"Kite network error ({type(exc).__name__}): {exc}") from exc
        return _parse_kite_response(response)

    def get_profile(self) -> dict[str, Any]:
        return self._request("GET", "/user/profile") or {}

    def get_margins(self, segment: str = "equity") -> dict[str, Any]:
        return self._request("GET", f"/user/margins/{segment}") or {}

    def get_holdings(self) -> list[dict[str, Any]]:
        return self._request("GET", "/portfolio/holdings") or []

    def get_positions(self) -> dict[str, Any]:
        return self._request("GET", "/portfolio/positions") or {}

    def get_orders(self) -> list[dict[str, Any]]:
        return self._request("GET", "/orders") or []

    def place_order(
        self,
        *,
        exchange: str,
        tradingsymbol: str,
        transaction_type: str,
        quantity: int,
        product: str = "CNC",
        order_type: str = "MARKET",
        price: float | None = None,
        trigger_price: float | None = None,
        validity: str = "DAY",
        variety: str = "regular",
        tag: str = "UNISYNC",
    ) -> dict[str, Any]:
        """Validate order parameters and submit a Kite Connect v3 order."""
        exch = (exchange or "").strip().upper()
        symbol = (tradingsymbol or "").strip().upper()
        side = (transaction_type or "").strip().upper()
        prod = (product or "").strip().upper()
        otype = (order_type or "").strip().upper()
        val = (validity or "DAY").strip().upper()

        if exch not in VALID_EXCHANGES:
            raise ValueError(f"Unsupported exchange '{exch}'. Expected one of {VALID_EXCHANGES}.")
        if not symbol:
            raise ValueError("Trading symbol is required.")
        if side not in ("BUY", "SELL"):
            raise ValueError("Transaction type must be BUY or SELL.")
        if int(quantity) <= 0:
            raise ValueError("Order quantity must be greater than zero.")
        if prod not in VALID_PRODUCTS:
            raise ValueError(f"Unsupported product '{prod}'. Expected one of {VALID_PRODUCTS}.")
        if otype not in VALID_ORDER_TYPES:
            raise ValueError(f"Unsupported order type '{otype}'. Expected one of {VALID_ORDER_TYPES}.")
        if val not in VALID_VALIDITIES:
            raise ValueError(f"Unsupported validity '{val}'. Expected one of {VALID_VALIDITIES}.")

        payload: dict[str, Any] = {
            "exchange": exch,
            "tradingsymbol": symbol,
            "transaction_type": side,
            "quantity": int(quantity),
            "product": prod,
            "order_type": otype,
            "validity": val,
        }
        if otype in ("LIMIT", "SL"):
            if price is None or float(price) <= 0:
                raise ValueError(f"A positive limit price is required for {otype} orders.")
            payload["price"] = round(float(price), 2)
        if otype in ("SL", "SL-M"):
            if trigger_price is None or float(trigger_price) <= 0:
                raise ValueError(f"A positive trigger price is required for {otype} orders.")
            payload["trigger_price"] = round(float(trigger_price), 2)

        clean_tag = "".join(ch for ch in (tag or "") if ch.isalnum())[:8]
        if clean_tag:
            payload["tag"] = clean_tag

        return self._request("POST", f"/orders/{variety}", data=payload) or {}

    def cancel_order(self, order_id: str, variety: str = "regular") -> dict[str, Any]:
        clean_id = (order_id or "").strip()
        if not clean_id:
            raise ValueError("Order ID is required to cancel an order.")
        return self._request("DELETE", f"/orders/{variety}/{clean_id}") or {}
