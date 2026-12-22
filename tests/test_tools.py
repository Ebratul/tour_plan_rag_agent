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


def test_propose_needs_login():
    from app.tools import propose_hotel_booking
    msg = propose_hotel_booking.invoke({"type": "tool_call", "id": "9", "name": "propose_hotel_booking", "args": {"room_id": "x", "check_in": "2027-01-10", "check_out": "2027-01-11", "guests": 1}})
    assert "not logged in" in msg.content
    assert msg.artifact == []


def test_propose_tools_hide_user_id_from_model():
    from app.tools import propose_bus_booking, propose_hotel_booking, propose_trip_plan
    for t in (propose_bus_booking, propose_hotel_booking, propose_trip_plan):
        props = t.tool_call_schema.model_json_schema()["properties"]
        assert "config" not in props and "user_id" not in props and "userId" not in props


@needs_backend
def test_propose_bus_booking_returns_action_card_and_books_nothing():
    from app.tools import propose_bus_booking, bus_seats
    trips = httpx.get(f"{get_settings().backend_url}/api/v1/bus-trips", params={"limit": 1, "sortBy": "departureAt", "sortOrder": "desc"}).json()["data"]
    trip = trips[0]["id"]
    seats = bus_seats.invoke({"trip_id": trip})
    seat = seats.split(": ")[1].split(", ")[-1]
    user = httpx.get(f"{get_settings().backend_url}/health").json()  # noqa: F841 backend reachable
    import os
    uid = os.environ.get("TEST_USER_ID")
    if not uid:
        pytest.skip("TEST_USER_ID not set")
    msg = propose_bus_booking.invoke({"type": "tool_call", "id": "8", "name": "propose_bus_booking", "args": {"trip_id": trip, "seats": [seat], "phone": "01711000001"}}, config={"configurable": {"user_id": uid}})
    assert msg.artifact and msg.artifact[0]["type"] == "action"
    assert msg.artifact[0]["status"] == "PENDING"
