"""Tools the agent can call. Each one reads real data from the backend; none of them can book or pay."""
import re
from datetime import datetime
from zoneinfo import ZoneInfo

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

from . import backend_client
from .runtime_config import get_config
from .vectorstore import retrieve


def _t(v: object) -> str:
    if isinstance(v, dict):
        return str(v.get("en") or v.get("bn") or "")
    return str(v or "")


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower().replace("'", "")).strip("-")


@tool(response_format="content_and_artifact")
def search_knowledge(query: str) -> tuple[str, list]:
    """Search the travel guide: destinations, attractions, famous foods and where to eat them, hotels, restaurants, tips and budgets. Use it for any general travel question."""
    hits = retrieve(get_config(), query)
    if not hits:
        return "No guide content found.", []
    return "\n\n".join(f"[{h['type']}] {h['title']}: {h['text']}" for h in hits), []


@tool(response_format="content_and_artifact")
def search_destinations(query: str = "") -> tuple[str, list]:
    """List tourist destinations in Bangladesh, optionally filtered by a name."""
    data = backend_client.get("/destinations", {"searchTerm": query, "limit": 8})["data"]
    cards = [{"type": "destination", "id": d["id"], "title": _t(d["name"]), "subtitle": _t(d.get("summary"))[:90], "image": d.get("coverImage"), "price": d.get("avgBudgetPerDay"), "href": f"/destinations/{d['slug']}"} for d in data]
    text = "\n".join(f"- {_t(d['name'])} (slug {d['slug']}): {_t(d.get('summary'))} Budget about {d.get('avgBudgetPerDay')} BDT/day." for d in data)
    return text or "No destinations found.", cards


@tool(response_format="content_and_artifact")
def search_hotels(destination: str = "coxs-bazar", max_price_per_night: int | None = None, guests: int | None = None, sort: str = "value") -> tuple[str, list]:
    """Find approved hotels at a destination. sort is one of value (best value for money), price (cheapest first) or rating. Prices are BDT per night."""
    dest = backend_client.get(f"/destinations/{_slug(destination)}")["data"]
    params = {"destinationId": dest["id"], "maxPrice": max_price_per_night, "guests": guests, "sortBy": sort, "sortOrder": "asc" if sort == "price" else "desc", "limit": 5}
    data = backend_client.get("/hotels", params)["data"]
    cards = [{"type": "hotel", "id": h["id"], "title": _t(h["name"]), "subtitle": f"{h['starRating']}★ · {h['address']}", "price": h.get("minPrice"), "image": (h.get("images") or [None])[0], "href": f"/hotels/{h['slug']}"} for h in data]
    text = "\n".join(f"- {_t(h['name'])} (hotel slug {h['slug']}): {h['starRating']} star, rating {h['avgRating']}, from {h.get('minPrice')} BDT/night, {h['address']}. Amenities: {', '.join(h['amenities'][:5])}." for h in data)
    return text or f"No hotels found in {_t(dest['name'])} for these filters.", cards


@tool(response_format="content_and_artifact")
def search_bus_trips(from_district: str, to_district: str, travel_date: str) -> tuple[str, list]:
    """Find scheduled buses between two districts on a date (YYYY-MM-DD). District examples: dhaka, chattogram, coxs-bazar, bandarban, sylhet."""
    frm, to = _slug(from_district), _slug(to_district)
    data = backend_client.get("/bus-trips", {"from": frm, "to": to, "date": travel_date, "limit": 6})["data"]
    cards = [
        {
            "type": "bus", "id": t["id"], "title": f"{t['bus']['operator']['name']} · {t['bus']['type'].replace('_', ' ')}",
            "subtitle": f"{t['departureAt'][11:16]} UTC departure · {t['availableSeats']} seats left", "price": t["fare"],
            "href": f"/bus?from={frm}&to={to}&date={travel_date}&trip={t['id']}",
        }
        for t in data
    ]
    text = "\n".join(f"- trip id {t['id']}: {t['bus']['operator']['name']} {t['bus']['type']} departs {t['departureAt']} (UTC) from {t['boardingPoint']}, arrives {t['arrivalAt']}, fare {t['fare']} BDT, {t['availableSeats']} seats left." for t in data)
    return text or f"No buses from {frm} to {to} on {travel_date}.", cards


@tool(response_format="content_and_artifact")
def search_food_today(kind: str = "all", query: str = "") -> tuple[str, list]:
    """Food available today. kind is all, restaurant or homemade. Homemade dishes are cooked by local families."""
    cards, lines = [], []
    if kind in ("all", "homemade"):
        for d in backend_client.get("/dishes", {"today": "true", "searchTerm": query, "limit": 8})["data"]:
            left = d["maxPortions"] - d["soldPortions"]
            lines.append(f"- Homemade {_t(d['name'])} by {_t(d['kitchen']['name'])}, {d['price']} BDT, {left} portions left ({d['mealType'].lower()}).")
            cards.append({"type": "kitchen", "id": d["id"], "title": _t(d["name"]), "subtitle": f"{_t(d['kitchen']['name'])} · {left} left", "price": d["price"], "image": d.get("image"), "href": f"/food/kitchens/{d['kitchen']['slug']}"})
    if kind in ("all", "restaurant"):
        for m in backend_client.get("/menu-items", {"today": "true", "searchTerm": query, "limit": 8})["data"]:
            lines.append(f"- {_t(m['name'])} at {_t(m['restaurant']['name'])}, {m['price']} BDT.")
            cards.append({"type": "food", "id": m["id"], "title": _t(m["name"]), "subtitle": _t(m["restaurant"]["name"]), "price": m["price"], "image": m.get("image"), "href": f"/food/restaurants/{m['restaurant']['slug']}"})
    return "\n".join(lines) or "Nothing is on today's menu yet.", cards[:8]


@tool(response_format="content_and_artifact")
def search_shops(query: str = "") -> tuple[str, list]:
    """Local shops and their products (souvenirs, dry fish, handicraft, clothing) with price and stock. Use for shopping questions."""
    cards, lines = [], []
    for p in backend_client.get("/products", {"searchTerm": query, "limit": 8})["data"]:
        stock = "in stock" if p["stock"] > 0 else "out of stock"
        lines.append(f"- {_t(p['name'])} at {_t(p['shop']['name'])}, {p['price']} BDT, {stock}.")
        cards.append({"type": "shop", "id": p["id"], "title": _t(p["name"]), "subtitle": _t(p["shop"]["name"]), "price": p["price"], "image": (p.get("images") or [None])[0], "href": f"/shops/{p['shop']['slug']}"})
    if not lines:
        for s in backend_client.get("/shops", {"searchTerm": query, "limit": 6})["data"]:
            lines.append(f"- {_t(s['name'])} ({s['category']}) at {s['address']}.")
            cards.append({"type": "shop", "id": s["id"], "title": _t(s["name"]), "subtitle": s["category"], "image": (s.get("images") or [None])[0], "href": f"/shops/{s['slug']}"})
    return "\n".join(lines) or "No shops or products found.", cards


@tool
def estimate_trip_budget(days: int, travellers: int, hotel_price_per_night: int, bus_fare_per_person: int, food_per_person_per_day: int = 700, local_transport_per_day: int = 800) -> str:
    """Estimate a total trip budget in BDT. bus_fare_per_person is one way; the estimate includes the return bus. Rooms assume two travellers per room."""
    nights = max(days - 1, 1)
    rooms = max(1, -(-travellers // 2))
    parts = {
        "bus (both ways)": bus_fare_per_person * 2 * travellers,
        "hotel": hotel_price_per_night * nights * rooms,
        "food": food_per_person_per_day * days * travellers,
        "local transport": local_transport_per_day * days,
    }
    subtotal = sum(parts.values())
    buffer = round(subtotal * 0.1)
    lines = [f"{k}: {v:,} BDT" for k, v in parts.items()] + [f"buffer 10%: {buffer:,} BDT", f"total: {subtotal + buffer:,} BDT"]
    return "\n".join(lines)


@tool(response_format="content_and_artifact")
def plan_trip(destination: str, start_date: str, end_date: str, travellers: int = 2, budget: int = 0, origin_district: str = "dhaka") -> tuple[str, list]:
    """Build a full trip plan: bus there, value-ranked hotels, a day by day plan with famous local food, bus back and a budget split.
    destination is a destination slug such as coxs-bazar or bandarban; origin_district is a district slug such as dhaka or chattogram.
    Dates are YYYY-MM-DD: start_date is the first day at the destination, end_date the last day. budget is the total in BDT (0 = about 12,000 per traveller).
    This only suggests; it books nothing. Show the user the plan card so they can save it and book."""
    travellers = max(1, min(int(travellers), 20))
    total = int(budget) if budget and budget >= 1000 else travellers * 12000
    body = {"origin": origin_district, "destination": _slug(destination), "startDate": start_date, "endDate": end_date, "travellers": travellers, "budget": total, "preferences": []}
    try:
        s = backend_client.post("/tour-plans/suggest", body)["data"]
    except Exception as err:  # the backend explains bad dates or places in its message
        return f"Could not build a plan: {err}", []
    sel = s["selection"]
    out = next((o for o in s["outbound"] if o["tripId"] == sel["outboundTripId"]), None)
    back = next((o for o in s["inbound"] if o["tripId"] == sel["returnTripId"]), None)
    stay = next((h for h in s["hotels"] if h["roomId"] == sel["roomId"]), None)
    b = s["breakdown"]
    lines = [f"Plan: {_t(s['origin']['name'])} to {_t(s['destination']['name'])}, {s['startDate']} to {s['endDate']} ({s['nights']} nights), {travellers} travellers."]
    lines.append(f"Bus there: {out['operator']} {out['busType']} leaving {out['departureAt']}, {out['total']:,} BDT for all." if out else "Bus there: none found for that day.")
    lines.append(f"Stay: {_t(stay['name'])}, {_t(stay['roomTitle'])} x{stay['units']}, {stay['stayCost']:,} BDT." if stay else "Stay: no free room for these dates.")
    lines.append(f"Bus back: {back['operator']} {back['busType']} leaving {back['departureAt']}, {back['total']:,} BDT." if back else "Bus back: none found for that day.")
    for d in s["itinerary"]:
        lines.append(f"Day {d['day']} ({d['date']}): " + "; ".join(f"{i['time']} {_t(i['title'])}" for i in d["items"]))
    lines.append(f"Budget {b['budget']:,} BDT. Estimated total {b['total']:,} BDT (bus {b['transport']:,}, stay {b['stay']:,}, food {b['food']:,}, tickets and rides {b['activities']:,}, buffer {b['buffer']:,}). " + ("Over budget." if b["overBudget"] else f"{b['remaining']:,} BDT left."))
    href = f"/plan?origin={s['origin']['slug']}&destination={s['destination']['slug']}&start={s['startDate']}&end={s['endDate']}&travellers={travellers}&budget={total}"
    card = {"type": "plan", "id": f"plan-{s['destination']['slug']}-{s['startDate']}", "title": f"{_t(s['destination']['name'])} · {s['nights'] + 1} days", "subtitle": f"{s['startDate']} → {s['endDate']} · {travellers} travellers", "price": b["total"], "image": s["destination"].get("coverImage"), "href": href}
    return "\n".join(lines), [card]


def _user_id(config: RunnableConfig | None) -> str | None:
    """The signed-in traveller, set by the server for this chat. Never taken from the model."""
    return ((config or {}).get("configurable") or {}).get("user_id")


@tool
def bus_seats(trip_id: str) -> str:
    """List the free seats on a bus trip (trip id from search_bus_trips). Use it before proposing a bus booking."""
    data = backend_client.get(f"/bus-trips/{trip_id}/seats")["data"]
    free = [s["seatNo"] for row in data["layout"] for s in row if not s["booked"]]
    return f"{len(free)} free seats: {', '.join(free[:60])}" if free else "No free seats on this trip."


@tool
def hotel_rooms(hotel_slug: str, check_in: str, check_out: str) -> str:
    """List the rooms of a hotel with room id, capacity, price per night and free units for the dates (YYYY-MM-DD). Use it before proposing a hotel booking."""
    hotel = backend_client.get(f"/hotels/{_slug(hotel_slug)}")["data"]
    lines = []
    for r in hotel.get("rooms", []):
        free = backend_client.get(f"/rooms/{r['id']}/availability", {"checkIn": check_in, "checkOut": check_out})["data"]["available"]
        lines.append(f"- room id {r['id']}: {_t(r['title'])}, fits {r['capacity']}, {r['pricePerNight']} BDT/night, {free} free")
    return f"{_t(hotel['name'])} rooms for {check_in} to {check_out}:\n" + "\n".join(lines) if lines else "This hotel has no rooms listed."


def _propose(body: dict, config: RunnableConfig | None) -> tuple[str, list]:
    user_id = _user_id(config)
    if not user_id:
        return "The traveller is not logged in. Ask them to log in first, then try again. Nothing was booked.", []
    try:
        card = backend_client.post("/chat-actions/propose", {**body, "userId": user_id})["data"]
    except backend_client.BackendError as err:
        return f"Could not prepare the booking: {err}. Nothing was booked.", []
    return (
        f"A booking request is ready for {card['total']:,} BDT. It is NOT booked yet: the traveller must press Confirm on the card within 15 minutes. "
        "Tell them that in one short sentence.",
        [card],
    )


@tool(response_format="content_and_artifact")
def propose_bus_booking(trip_id: str, seats: list[str], phone: str = "", config: RunnableConfig = None) -> tuple[str, list]:  # type: ignore[assignment]
    """Prepare a bus ticket for the traveller to confirm. seats are labels like A1, B2 from bus_seats. phone is only needed if the traveller gives one.
    This does not book: the traveller confirms on the card."""
    return _propose({"kind": "BUS_TICKET", "tripId": trip_id, "seats": [x.strip().upper() for x in seats], **({"phone": phone} if phone else {})}, config)


@tool(response_format="content_and_artifact")
def propose_hotel_booking(room_id: str, check_in: str, check_out: str, guests: int, rooms: int = 1, config: RunnableConfig = None) -> tuple[str, list]:  # type: ignore[assignment]
    """Prepare a hotel booking for the traveller to confirm. room_id comes from hotel_rooms; dates are YYYY-MM-DD.
    This does not book: the traveller confirms on the card."""
    return _propose({"kind": "HOTEL_BOOKING", "roomId": room_id, "checkIn": check_in, "checkOut": check_out, "guests": guests, "units": rooms}, config)


@tool(response_format="content_and_artifact")
def propose_trip_plan(destination: str, start_date: str, end_date: str, travellers: int = 2, budget: int = 0, origin_district: str = "dhaka", config: RunnableConfig = None) -> tuple[str, list]:  # type: ignore[assignment]
    """Prepare to save a trip plan to the traveller's account (they confirm on the card). Use after plan_trip when they want to keep it."""
    travellers = max(1, min(int(travellers), 20))
    total = int(budget) if budget and budget >= 1000 else travellers * 12000
    return _propose({"kind": "TOUR_PLAN", "origin": origin_district, "destination": _slug(destination), "startDate": start_date, "endDate": end_date, "travellers": travellers, "budget": total}, config)


@tool
def today_date() -> str:
    """Today's date in Bangladesh (YYYY-MM-DD). Use it to resolve words like today, tomorrow or this Friday."""
    return datetime.now(ZoneInfo("Asia/Dhaka")).date().isoformat()


TOOLS = [search_knowledge, search_destinations, search_hotels, hotel_rooms, search_bus_trips, bus_seats, search_food_today, search_shops, plan_trip, estimate_trip_budget, today_date, propose_bus_booking, propose_hotel_booking, propose_trip_plan]
