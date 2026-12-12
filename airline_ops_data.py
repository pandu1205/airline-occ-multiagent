"""
Operational data and domain-isolated tools for Airline Departures & Arrivals Operations.

Each specialist agent (Arrivals, Departures, Crew & Passenger Recovery) receives only
the tools belonging to its operational subdomain, ensuring strict tool specialization
and preventing cross-domain confusion.
"""

from __future__ import annotations

from langchain_core.tools import tool

# ==============================================================================
# LIVE HUB OPERATIONS SNAPSHOT (Simulated OCC Database - Delhi Hub DEL / T3)
# ==============================================================================

AIRPORT_WEATHER_RUNWAYS = {
    "DEL": {
        "airport": "Indira Gandhi International (DEL)",
        "active_runways": "RWY 28/10 (CAT-IIIB active), RWY 29R/11L closed for rubber removal until 19:30 IST",
        "weather": "Crosswind 24 kt gusting 34 kt from 310 deg; visibility 900m RVR; thunderstorm cell 18 NM NW",
        "arrival_delay_avg_min": 28,
        "holding_pattern": "Average 22 min holding on STARs from West/North; ATC arrival spacing 10 NM",
        "notam": "RWY 29R/11L maintenance closure 16:00-19:30 IST; Terminal 3 stands 14-18 under hydrant fueling check",
    },
    "LHR": {
        "airport": "London Heathrow (LHR)",
        "active_runways": "RWY 27L arrivals / RWY 27R departures",
        "weather": "Light rain, wind 260/14 kt, CAVOK",
        "arrival_delay_avg_min": 12,
        "holding_pattern": "10 min Bovingdon stack",
        "notam": "STRICT NIGHT CURFEW: No unscheduled quota-count departures after 22:55 UTC (04:25 IST next day); arrivals restricted after 23:30 UTC",
    },
    "BOM": {
        "airport": "Mumbai Chhatrapati Shivaji Maharaj (BOM)",
        "active_runways": "RWY 27 single-runway ops",
        "weather": "Moderate monsoon showers, gusty 22 kt, ceiling 1200 ft",
        "arrival_delay_avg_min": 35,
        "holding_pattern": "25 min holding eastbound",
        "notam": "Single-runway high-intensity operations; slot tolerance -5/+10 min",
    },
    "DXB": {
        "airport": "Dubai International (DXB)",
        "active_runways": "RWY 30L/30R",
        "weather": "Clear, 34C, wind 310/10 kt",
        "arrival_delay_avg_min": 5,
        "holding_pattern": "None",
        "notam": "No curfew; standard 15-min CTOT tolerance",
    },
}

INBOUND_FLIGHTS = {
    "HZ402": {
        "flight": "HZ402",
        "route": "BOM -> DEL",
        "tail": "VT-HZ4",
        "aircraft": "B787-9 (Widebody)",
        "sta": "17:10 IST",
        "eta": "18:35 IST",
        "delay_min": 85,
        "cause": "BOM single-runway congestion + DEL RWY 29R closure holding pattern",
        "fuel_remaining": "5,400 kg (38 min holding margin remaining; diversion trigger at 19:05 IST)",
        "assigned_stand": "Gate 15 (Widebody Contact) - WARNING: Hydrant fueling check NOTAM active on Stands 14-18",
        "cargo_baggage": "248 pax bags + 14 LD3 cargo containers (Priority Pharma cold-chain on ULDs 4-5)",
        "min_turnaround_min": 75,
    },
    "HZ118": {
        "flight": "HZ118",
        "route": "BLR -> DEL",
        "tail": "VT-HZ1",
        "aircraft": "A320neo (Narrowbody)",
        "sta": "17:30 IST",
        "eta": "18:10 IST",
        "delay_min": 40,
        "cause": "Late inbound crew rotation + DEL arrival spacing",
        "fuel_remaining": "3,100 kg (45 min margin)",
        "assigned_stand": "Gate 24 (Narrowbody Contact)",
        "cargo_baggage": "156 pax bags, bulk loaded",
        "min_turnaround_min": 45,
    },
    "HZ709": {
        "flight": "HZ709",
        "route": "SIN -> DEL",
        "tail": "VT-HZ9",
        "aircraft": "A350-900 (Widebody)",
        "sta": "16:50 IST",
        "eta": "18:50 IST",
        "delay_min": 120,
        "cause": "En-route weather reroute over Bay of Bengal + DEL crosswind holding",
        "fuel_remaining": "7,800 kg (32 min holding margin; alternate JAI on standby)",
        "assigned_stand": "Gate 12 (Widebody Contact)",
        "cargo_baggage": "284 pax bags + 18 LD3 containers",
        "min_turnaround_min": 90,
    },
    "HZ204": {
        "flight": "HZ204",
        "route": "HYD -> DEL",
        "tail": "VT-HZ2",
        "aircraft": "A320neo (Narrowbody)",
        "sta": "16:20 IST",
        "eta": "16:15 IST (LANDED - ON BLOCKS)",
        "delay_min": 0,
        "cause": "On time",
        "fuel_remaining": "Refueled",
        "assigned_stand": "Remote Stand 62 (Maintenance Buffer)",
        "cargo_baggage": "Offload complete",
        "min_turnaround_min": 40,
    },
}

OUTBOUND_FLIGHTS = {
    "HZ501": {
        "flight": "HZ501",
        "paired_inbound": "HZ402",
        "tail": "VT-HZ4",
        "aircraft": "B787-9 (Widebody)",
        "route": "DEL -> LHR",
        "std": "19:15 IST",
        "booked_pax": 262,
        "capacity": 280,
        "assigned_gate": "Gate 15",
        "atc_ctot_slot": "19:25 IST (valid 19:15-19:40 IST; next available Europe slot 20:55 IST)",
        "curfew_constraint": "Flight time 9h20m. Must depart DEL <= 20:05 IST to land at LHR before 23:30 UTC curfew arrival cutoff (05:00 IST next day)!",
        "pushback_status": "Waiting on inbound VT-HZ4",
    },
    "HZ305": {
        "flight": "HZ305",
        "paired_inbound": "HZ118",
        "tail": "VT-HZ1",
        "aircraft": "A320neo (Narrowbody)",
        "route": "DEL -> DXB",
        "std": "18:45 IST",
        "booked_pax": 174,
        "capacity": 180,
        "assigned_gate": "Gate 24",
        "atc_ctot_slot": "18:55 IST (flexible +/- 20 min)",
        "curfew_constraint": "No destination curfew at DXB.",
        "pushback_status": "Boarding gate staffed; waiting on inbound VT-HZ1",
    },
    "HZ812": {
        "flight": "HZ812",
        "paired_inbound": "HZ709",
        "tail": "VT-HZ9",
        "aircraft": "A350-900 (Widebody)",
        "route": "DEL -> FRA",
        "std": "20:00 IST",
        "booked_pax": 295,
        "capacity": 310,
        "assigned_gate": "Gate 12",
        "atc_ctot_slot": "20:10 IST (next slot 21:30 IST)",
        "curfew_constraint": "FRA night curfew 23:00-05:00 CET: arrival must be before 23:00 CET (must depart DEL <= 20:40 IST or hold until morning).",
        "pushback_status": "Waiting on inbound VT-HZ9",
    },
    "HZ215": {
        "flight": "HZ215",
        "paired_inbound": "HZ204",
        "tail": "VT-HZ2",
        "aircraft": "A320neo (Narrowbody)",
        "route": "DEL -> CCU",
        "std": "22:30 IST",
        "booked_pax": 112,
        "capacity": 180,
        "assigned_gate": "Gate 28",
        "atc_ctot_slot": "22:35 IST",
        "curfew_constraint": "No curfew.",
        "pushback_status": "Aircraft VT-HZ2 is currently idle on Remote Stand 62 until 21:30 IST.",
    },
}

GATES_AND_STANDS = {
    "Gate 11": {"type": "Widebody Contact (A350/B787/B777)", "status": "OCCUPIED until 18:20 IST, FREE 18:25-21:30 IST", "fuel_hydrant": "OPERATIONAL", "aerobridge": "Dual bridge OK"},
    "Gate 12": {"type": "Widebody Contact (A350/B787)", "status": "RESERVED for HZ709/HZ812", "fuel_hydrant": "OPERATIONAL", "aerobridge": "Dual bridge OK"},
    "Gate 15": {"type": "Widebody Contact (B787/A330)", "status": "RESTRICTED - Hydrant fueling offline until 20:30 IST (bowser truck adds +20 min turnaround)", "fuel_hydrant": "OFFLINE", "aerobridge": "Single bridge OK"},
    "Gate 19": {"type": "Widebody Contact (B787/A350)", "status": "AVAILABLE NOW through 22:00 IST", "fuel_hydrant": "OPERATIONAL", "aerobridge": "Dual bridge OK"},
    "Gate 24": {"type": "Narrowbody Contact (A320/B737)", "status": "RESERVED for HZ118/HZ305", "fuel_hydrant": "OPERATIONAL", "aerobridge": "OK"},
    "Gate 26": {"type": "Narrowbody Contact (A320/B737)", "status": "AVAILABLE NOW through 20:45 IST", "fuel_hydrant": "OPERATIONAL", "aerobridge": "OK"},
    "Stand 62": {"type": "Remote Stand (Narrowbody)", "status": "OCCUPIED by idle VT-HZ2 (A320neo)", "fuel_hydrant": "Bowser", "aerobridge": "Bus boarding"},
    "Stand 65": {"type": "Remote Stand (Widebody)", "status": "AVAILABLE NOW (requires 18 min tow + bus boarding)", "fuel_hydrant": "Bowser", "aerobridge": "Bus boarding"},
}

SPARE_TAILS_AND_SWAPS = {
    "VT-HZ6": {
        "aircraft": "B787-9 (Widebody)",
        "location": "DEL Hangar Bay 2 (tow to Gate 19 takes 20 min)",
        "availability": "Available from 18:15 IST after scheduled A-check sign-off (ETA release 18:10 IST)",
        "next_scheduled_flight": "None until 06:00 IST tomorrow",
        "suitable_for": ["HZ501 (DEL -> LHR)"],
    },
    "VT-HZ2": {
        "aircraft": "A320neo (Narrowbody)",
        "location": "DEL Remote Stand 62 (tow to Gate 26 takes 12 min)",
        "availability": "AVAILABLE IMMEDIATELY (idle 16:15-21:30 IST; its next flight HZ215 DEL->CCU at 22:30 IST can absorb VT-HZ1 after turnaround)",
        "next_scheduled_flight": "HZ215 at 22:30 IST",
        "suitable_for": ["HZ305 (DEL -> DXB)"],
    },
    "VT-HZ8": {
        "aircraft": "A350-900 (Widebody)",
        "location": "DEL Remote Stand 64",
        "availability": "INACTIVE - Engine bleed valve MEL repair, earliest release 23:00 IST",
        "next_scheduled_flight": "Maintenance hold",
        "suitable_for": [],
    },
}

CREW_ROSTER = {
    "HZ501": {
        "flight": "HZ501 (DEL -> LHR, B787-9)",
        "assigned_crew": "Capt. Vikram Sethi + FO Meera Nair + 10 Cabin Crew",
        "duty_start": "16:45 IST (inbound briefing/positioning)",
        "max_fdp_hours": 13.0,
        "scheduled_block_hours": 9.33,
        "legal_departure_cutoff": "19:55 IST (after 19:55 IST, planned 9h20m flight + post-flight exceeds 13h00m DGCA FDTL limit!)",
        "reserve_crew_available": "Reserve B787-9 Set R-WB1 (2 pilots + 10 cabin crew) on airport standby at DEL T3; callout-to-cockpit ready in 35 min; fresh 13h00m FDP clock.",
    },
    "HZ305": {
        "flight": "HZ305 (DEL -> DXB, A320neo)",
        "assigned_crew": "Capt. Arjun Kulkarni + FO Rhea Das + 4 Cabin Crew",
        "duty_start": "15:15 IST",
        "max_fdp_hours": 12.0,
        "scheduled_block_hours": 3.75,
        "legal_departure_cutoff": "21:30 IST (plenty of FDP margin)",
        "reserve_crew_available": "Reserve A320 Set R-NB2 on 45-min standby at DEL.",
    },
    "HZ812": {
        "flight": "HZ812 (DEL -> FRA, A350-900)",
        "assigned_crew": "Capt. Ananya Iyer + FO Rohan Verma + 11 Cabin Crew",
        "duty_start": "17:30 IST",
        "max_fdp_hours": 13.5,
        "scheduled_block_hours": 8.75,
        "legal_departure_cutoff": "21:15 IST",
        "reserve_crew_available": "NO fresh A350 cockpit crew on airport standby until 21:45 IST (home standby takes 90 min).",
    },
}

PASSENGER_MANIFEST = {
    "HZ501": {
        "total_pax": 262,
        "tight_connections": "44 pax arriving on HZ118 (BLR->DEL, ETA 18:10 IST) connecting to HZ501 (DEL->LHR); 18 pax connecting at LHR to transatlantic partners",
        "special_care": "6 PRM wheelchair pax, 3 unaccompanied minors, 14 Gold/Platinum VIPs",
        "rebooking_options": "Next DEL->LHR seat capacity tonight: only 19 seats across partner airlines; hotel + EU261/UK261 care & compensation if delayed >3h or cancelled: est. INR 1.45 Crore (~$175,000)",
    },
    "HZ305": {
        "total_pax": 174,
        "tight_connections": "31 pax from domestic feeder HZ118 connecting to HZ305; 52 pax connecting onward at DXB (21:55 UTC bank)",
        "special_care": "2 medical stretchers/oxygen cases, 8 business class corporate accounts",
        "rebooking_options": "Later DEL->DXB flight at 22:15 IST has 28 open seats; missed DXB bank incurs INR 28 Lakh (~$34,000) hotel/reaccommodation cost",
    },
    "HZ812": {
        "total_pax": 295,
        "tight_connections": "68 pax connecting at FRA to European bank; 22 pax inbound from BOM on HZ402 (ETA 18:35 IST)",
        "special_care": "4 PRM wheelchair pax, 1 diplomatic courier",
        "rebooking_options": "If FRA curfew missed, forced overnight delay costs INR 1.85 Crore (~$222,000) + EU261 claims",
    },
}


# ==============================================================================
# SPECIALIST TOOLSET 1: ARRIVALS & TURNAROUND TOOLS
# ==============================================================================

@tool
def get_inbound_flight_status(flight_or_tail: str) -> str:
    """Look up live inbound arrival ETA, delay reason, fuel holding margin, stand assignment,
    and minimum ground turnaround time by flight number (e.g., HZ402) or tail (e.g., VT-HZ4)."""
    q = flight_or_tail.strip().upper()
    matches = []
    for code, info in INBOUND_FLIGHTS.items():
        if q in code or q in info["tail"] or q == "ALL":
            lines = [f"{k}: {v}" for k, v in info.items()]
            matches.append("\n".join(lines))
    if not matches:
        return "No inbound flight found matching '" + flight_or_tail + "'. Known inbounds: " + ", ".join(INBOUND_FLIGHTS.keys())
    return "\n---\n".join(matches)


@tool
def check_arrival_runway_and_weather(airport_code: str) -> str:
    """Check active arrival runways, crosswind/visibility weather, holding pattern delays,
    and NOTAM closures for an airport (DEL, LHR, BOM, DXB)."""
    code = airport_code.strip().upper()
    if code in AIRPORT_WEATHER_RUNWAYS:
        info = AIRPORT_WEATHER_RUNWAYS[code]
        return "\n".join(f"{k}: {v}" for k, v in info.items())
    return "No weather/runway data for '" + airport_code + "'. Available: " + ", ".join(AIRPORT_WEATHER_RUNWAYS.keys())


@tool
def calculate_turnaround_window(tail_reg: str) -> str:
    """Calculate turnaround feasibility between inbound arrival ETA and outbound departure STD
    for a specific aircraft tail (VT-HZ4, VT-HZ1, VT-HZ9, VT-HZ2)."""
    q = tail_reg.strip().upper()
    inbound = next((v for v in INBOUND_FLIGHTS.values() if q in v["tail"] or q in v["flight"]), None)
    outbound = next((v for v in OUTBOUND_FLIGHTS.values() if q in v["tail"] or q in v["flight"]), None)
    if not inbound:
        return "No turnaround data found for tail '" + tail_reg + "'."

    def _to_min(hhmm: str) -> int:
        token = hhmm.split()[0]
        h, m = map(int, token.split(":"))
        return h * 60 + m

    eta_min = _to_min(inbound["eta"])
    mgt = inbound["min_turnaround_min"]
    # Hydrant offline penalty on Gate 15
    gate_penalty = 20 if "Gate 15" in inbound["assigned_stand"] else 0
    earliest_etd_min = eta_min + mgt + gate_penalty
    eh, em = divmod(earliest_etd_min, 60)
    out_str = f"Inbound {inbound['flight']} ({inbound['tail']}, {inbound['aircraft']}) ETA: {inbound['eta']}.\n"
    out_str += f"Minimum Ground Time (MGT): {mgt} min"
    if gate_penalty:
        out_str += f" + {gate_penalty} min bowser fueling penalty (Gate 15 hydrant offline)"
    out_str += f" -> Earliest possible ETD with same tail: {eh:02d}:{em:02d} IST.\n"
    if outbound:
        std_min = _to_min(outbound["std"])
        slip = earliest_etd_min - std_min
        out_str += f"Paired Outbound {outbound['flight']} ({outbound['route']}) STD: {outbound['std']}.\n"
        if slip > 0:
            out_str += f"TURNAROUND DEFICIT: Outbound would slip by at least +{slip} min past STD ({eh:02d}:{em:02d} IST ETD)."
        else:
            out_str += f"TURNAROUND MARGIN: {-slip} min buffer before STD."
    return out_str


ARRIVALS_TOOLS = [get_inbound_flight_status, check_arrival_runway_and_weather, calculate_turnaround_window]


# ==============================================================================
# SPECIALIST TOOLSET 2: DEPARTURES, GATE & SLOT TOOLS
# ==============================================================================

@tool
def get_outbound_departure_status(flight_or_tail: str) -> str:
    """Look up outbound departure schedule, booked load, assigned gate, ATC CTOT slot,
    and destination curfew constraints by flight (HZ501, HZ305, HZ812, HZ215) or tail."""
    q = flight_or_tail.strip().upper()
    matches = []
    for code, info in OUTBOUND_FLIGHTS.items():
        if q in code or q in info["tail"] or q in info["paired_inbound"] or q == "ALL":
            matches.append("\n".join(f"{k}: {v}" for k, v in info.items()))
    if not matches:
        return "No outbound flight found matching '" + flight_or_tail + "'. Known outbounds: " + ", ".join(OUTBOUND_FLIGHTS.keys())
    return "\n---\n".join(matches)


@tool
def find_available_gates_and_stands(aircraft_type_or_terminal: str) -> str:
    """Inspect all Terminal 3 contact gates and remote stands, showing widebody/narrowbody
    compatibility, hydrant fueling status, and live availability windows."""
    q = aircraft_type_or_terminal.strip().lower()
    results = []
    for gate, info in GATES_AND_STANDS.items():
        text = f"{gate}: {info['type']} | Status: {info['status']} | Fuel: {info['fuel_hydrant']} | Bridge: {info['aerobridge']}"
        if "wide" in q and "Widebody" in info["type"]:
            results.append(text)
        elif "narrow" in q and "Narrowbody" in info["type"]:
            results.append(text)
        elif q in ("all", "", "t3", "del") or q in gate.lower() or q in info["type"].lower():
            results.append(text)
    if not results:
        results = [f"{g}: {i['type']} | {i['status']} | Fuel: {i['fuel_hydrant']}" for g, i in GATES_AND_STANDS.items()]
    return "\n".join(results)


@tool
def check_departure_slots_and_curfew(flight_number: str) -> str:
    """Check ATC departure CTOT slot window, next fallback slot, and destination night curfew
    hard deadline for an outbound flight (HZ501, HZ305, HZ812, HZ215)."""
    q = flight_number.strip().upper()
    if q not in OUTBOUND_FLIGHTS:
        return "Unknown outbound flight '" + flight_number + "'. Known: " + ", ".join(OUTBOUND_FLIGHTS.keys())
    info = OUTBOUND_FLIGHTS[q]
    dest = info["route"].split("->")[-1].strip()
    dest_info = AIRPORT_WEATHER_RUNWAYS.get(dest, {})
    return (
        f"Flight {q} ({info['route']}) | STD: {info['std']}\n"
        f"CTOT Slot: {info['atc_ctot_slot']}\n"
        f"Curfew Rule: {info['curfew_constraint']}\n"
        f"Destination Airport Advisory ({dest}): {dest_info.get('notam', 'None')}"
    )


DEPARTURES_TOOLS = [get_outbound_departure_status, find_available_gates_and_stands, check_departure_slots_and_curfew]


# ==============================================================================
# SPECIALIST TOOLSET 3: CREW LEGALITY, TAIL SWAP & PASSENGER RECOVERY TOOLS
# ==============================================================================

@tool
def check_crew_fdp_legality(flight_number: str) -> str:
    """Check Flight Duty Period (FDP / FDTL) legality cutoff for assigned flight crew
    and check standby reserve crew availability at DEL base (HZ501, HZ305, HZ812)."""
    q = flight_number.strip().upper()
    if q in CREW_ROSTER:
        info = CREW_ROSTER[q]
        return "\n".join(f"{k}: {v}" for k, v in info.items())
    return "No crew record for '" + flight_number + "'. Known: " + ", ".join(CREW_ROSTER.keys())


@tool
def analyze_passenger_connections(flight_number: str) -> str:
    """Inspect passenger manifest, tight inbound/outbound connections, PRM/VIP count,
    rebooking capacity, and estimated EU261/DGCA delay/cancellation financial exposure."""
    q = flight_number.strip().upper()
    if q in PASSENGER_MANIFEST:
        info = PASSENGER_MANIFEST[q]
        return f"Flight {q} Manifest:\n" + "\n".join(f"{k}: {v}" for k, v in info.items())
    return "No passenger manifest for '" + flight_number + "'. Known: " + ", ".join(PASSENGER_MANIFEST.keys())


@tool
def evaluate_tail_swap_options(aircraft_or_flight: str) -> str:
    """Evaluate available spare aircraft tails or idle narrowbody/widebody aircraft at DEL
    that could absorb a delayed outbound departure to protect slots, curfews, and connections."""
    q = aircraft_or_flight.strip().upper()
    lines = []
    for tail, info in SPARE_TAILS_AND_SWAPS.items():
        suitable = ", ".join(info["suitable_for"]) if info["suitable_for"] else "None"
        block = (
            f"Tail {tail} ({info['aircraft']})\n"
            f"  Location: {info['location']}\n"
            f"  Availability: {info['availability']}\n"
            f"  Next Scheduled Flight: {info['next_scheduled_flight']}\n"
            f"  Suitable Swap For: {suitable}"
        )
        if q in ("ALL", "") or q in tail or q in info["aircraft"].upper() or any(q in s for s in info["suitable_for"]):
            lines.append(block)
    if not lines:
        for tail, info in SPARE_TAILS_AND_SWAPS.items():
            lines.append(f"{tail} ({info['aircraft']}): {info['availability']} | Suitable: {info['suitable_for']}")
    return "\n---\n".join(lines)


CREW_PAX_TOOLS = [check_crew_fdp_legality, analyze_passenger_connections, evaluate_tail_swap_options]


# ==============================================================================
# PRESET SCENARIOS FOR ONE-CLICK DEMO & TESTING
# ==============================================================================

PRESET_SCENARIOS = {
    "1. Widebody Turnaround & LHR Curfew Crisis (HZ402 -> HZ501)": (
        "CRITICAL ALERT: Inbound HZ402 (BOM->DEL, B787-9 VT-HZ4) is delayed 85 min due to BOM congestion "
        "and DEL RWY 29R closure holding (new ETA 18:35 IST). It is paired to outbound HZ501 (DEL->LHR, STD 19:15 IST) "
        "with 262 passengers, a 19:25 IST CTOT slot, strict London Heathrow night curfew risk, Gate 15 hydrant fueling "
        "outage, and potential crew FDP timeout. Coordinate Arrivals, Departures/Gates, and Crew/Pax to build a "
        "compliant turnaround & recovery plan."
    ),
    "2. Narrowbody Tail-Swap Opportunity (HZ118 -> HZ305 DEL-DXB)": (
        "OPERATIONAL ALERT: Inbound HZ118 (BLR->DEL, A320neo VT-HZ1) is delayed 40 min (ETA 18:10 IST). "
        "Outbound HZ305 (DEL->DXB, STD 18:45 IST) has 174 pax including 52 connecting to the DXB evening bank and 31 "
        "transferring from HZ118 itself. Should we hold HZ305 for VT-HZ1 or execute an aircraft tail swap with an idle "
        "A320neo, and how should we manage connecting passengers and gate assignment?"
    ),
    "3. A350 Severe Weather Delay & Frankfurt Curfew (HZ709 -> HZ812)": (
        "MAJOR IROPS: Long-haul inbound HZ709 (SIN->DEL, A350-900 VT-HZ9) is delayed 120 min (ETA 18:50 IST) with "
        "only 32 min holding fuel margin. Outbound HZ812 (DEL->FRA, STD 20:00 IST, 295 pax) faces Frankfurt's 23:00 CET "
        "night curfew and a 20:10 IST ATC slot. Check spare A350 tails, A350 reserve crew availability, fuel diversion "
        "threshold, and passenger financial exposure to recommend the safest recovery option."
    ),
    "4. Multi-Flight Hub Storm Surge (All Active DEL T3 Flights)": (
        "HUB DISRUPTION: DEL Terminal 3 has RWY 29R/11L closed until 19:30 IST, 34-knot crosswinds, and Stands 14-18 "
        "hydrant fueling offline. Simultaneously assess HZ402/HZ501 (LHR), HZ118/HZ305 (DXB), and HZ709/HZ812 (FRA) to "
        "prioritize gate reallocations, tail swaps, reserve crew callouts, and curfew-critical departures."
    ),
}
