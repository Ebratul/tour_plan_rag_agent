"""Integration checks against a running backend (skipped when it is not reachable)."""
import httpx
import pytest

from app.config import get_settings
from app.tools import plan_trip, estimate_trip_budget, search_bus_trips, search_food_today, search_hotels, search_shops, _slug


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


def test_plan_trip_returns_a_plan_card():
    from datetime import date, timedelta
    start = (date.today() + timedelta(days=4)).isoformat()
    end = (date.today() + timedelta(days=7)).isoformat()
    msg = plan_trip.invoke({"type": "tool_call", "id": "4", "name": "plan_trip", "args": {"destination": "coxs-bazar", "start_date": start, "end_date": end, "travellers": 2, "budget": 30000}})
    assert msg.artifact and msg.artifact[0]["type"] == "plan"
    assert "Day 1" in msg.content and "Estimated total" in msg.content


def test_plan_trip_explains_bad_dates():
    msg = plan_trip.invoke({"type": "tool_call", "id": "5", "name": "plan_trip", "args": {"destination": "coxs-bazar", "start_date": "2020-01-05", "end_date": "2020-01-03"}})
    assert msg.artifact == [] and "Could not build a plan" in msg.content
