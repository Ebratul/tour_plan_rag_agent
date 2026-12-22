"""Integration checks against a running backend (skipped when it is not reachable)."""
import httpx
import pytest

from app.config import get_settings
from app.tools import estimate_trip_budget, search_bus_trips, search_food_today, search_hotels, search_shops, _slug


def backend_up() -> bool:
    try:
        return httpx.get(f"{get_settings().backend_url}/health", timeout=3).status_code == 200
    except Exception:
        return False


needs_backend = pytest.mark.skipif(not backend_up(), reason="backend not running")


def test_slug_normalises_names():
    assert _slug("Cox's Bazar") == "coxs-bazar"


def test_budget_includes_return_bus():
    out = estimate_trip_budget.invoke({"days": 3, "travellers": 2, "hotel_price_per_night": 4000, "bus_fare_per_person": 1000})
    assert "bus (both ways): 4,000 BDT" in out
    assert "total:" in out


@needs_backend
def test_search_hotels_returns_cards():
    msg = search_hotels.invoke({"type": "tool_call", "id": "1", "name": "search_hotels", "args": {"destination": "Cox's Bazar", "sort": "price"}})
    assert msg.artifact and msg.artifact[0]["type"] == "hotel"


@needs_backend
def test_search_food_today():
    msg = search_food_today.invoke({"type": "tool_call", "id": "2", "name": "search_food_today", "args": {"kind": "homemade"}})
    assert "Homemade" in msg.content


@needs_backend
def test_search_bus_no_results_is_graceful():
    msg = search_bus_trips.invoke({"type": "tool_call", "id": "3", "name": "search_bus_trips", "args": {"from_district": "dhaka", "to_district": "coxs-bazar", "travel_date": "2001-01-01"}})
    assert "No buses" in msg.content


@needs_backend
def test_search_shops_finds_dry_fish():
    msg = search_shops.invoke({"type": "tool_call", "id": "3", "name": "search_shops", "args": {"query": "shutki"}})
    assert msg.artifact and msg.artifact[0]["type"] == "shop"
    assert "BDT" in msg.content
