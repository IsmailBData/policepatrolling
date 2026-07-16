include "globals.mzn";
/*
   Objective-free baseline variant of patrol_routing.mzn.

   Identical constraint model (travel times, service times, time periods,
   no depot visits, no two vehicles at the same customer simultaneously),
   but with `solve satisfy` instead of `solve maximize total_points` —
   the solver returns ANY feasible patrol schedule, with no risk
   prioritization. Feed it a zeroed points matrix (see
   scripts/run_satisfy_baseline.py).

   Expects the same .dzn parameters as patrol_routing.mzn.
*/

int: num_locations;
int: depot;
int: num_vehicles;
int: num_time_periods;
int: period_length;

set of int: LOCATIONS;
set of int: CUSTOMERS;

array[LOCATIONS, LOCATIONS] of int: travel_time;
array[CUSTOMERS, 1..num_time_periods] of int: points;
array[LOCATIONS] of int: service_time;

/*---------------------------------------------------------------------
  Derived parameters
---------------------------------------------------------------------*/
int: maxTime =
    num_time_periods * period_length
    + max([ service_time[l] | l in LOCATIONS ]);

int: minTime = 0;

/*---------------------------------------------------------------------
  Decision variables
---------------------------------------------------------------------*/
% route[v, i]: the i-th location visited by vehicle v
array[1..num_vehicles, 1..num_locations] of var LOCATIONS: route;

% route_length[v]: how many positions (including the first position) are used by v
array[1..num_vehicles] of var 1..num_locations: route_length;

% arrival_time[v, i]: when vehicle v arrives at position i
array[1..num_vehicles, 1..num_locations] of var 0..maxTime: arrival_time;

% waiting_time[v, i]: how long vehicle v waits at location i (before departing)
array[1..num_vehicles, 1..(num_locations)] of var 0..maxTime: waiting_time;

% departure_time[v, i]: when vehicle v departs from location i
array[1..num_vehicles, 1..(num_locations)] of var 0..maxTime: departure_time;

% time_period_visit[v, i]: in which time period this visit falls
%  0 => "no valid period" (depot or unused)
%  1..num_time_periods => actual period
array[1..num_vehicles, 1..num_locations] of var minTime..num_time_periods: time_period_visit;

/*---------------------------------------------------------------------
  Basic route constraints
---------------------------------------------------------------------*/

% 1. Start at an arbitrary location at time = minTime (0).
constraint
  forall(v in 1..num_vehicles) (
    route[v,1] in LOCATIONS /\
    arrival_time[v,1] = minTime
  );

% 2. Beyond route_length[v], force depot + zero period + zero waiting
constraint
  forall(v in 1..num_vehicles, i in (route_length[v] + 1)..num_locations) (
    route[v,i] = depot /\
    time_period_visit[v,i] = 0 /\
    waiting_time[v,i] = 0
  );

/*---------------------------------------------------------------------
  Waiting + Arrival/Departure Time Progression
---------------------------------------------------------------------*/

% departure_time[v,i] = arrival_time[v,i] + service_time + waiting_time
constraint
  forall(v in 1..num_vehicles, i in 1..(num_locations)) (
    departure_time[v,i]
      = arrival_time[v,i] + service_time[route[v,i]] + waiting_time[v,i]
  );

% arrival_time[v, i+1] = departure_time[v,i] + travel_time
constraint
  forall(v in 1..num_vehicles) (
    forall(i in 1..(route_length[v] - 1)) (
      arrival_time[v, i+1]
        = departure_time[v,i]
          + travel_time[route[v, i], route[v, i+1]]
    )
  );

/*---------------------------------------------------------------------
  time_period_visit[v,i] derived from arrival_time[v,i] if route[v,i] in CUSTOMERS
---------------------------------------------------------------------*/
constraint
  forall(v in 1..num_vehicles, i in 1..num_locations) (
    time_period_visit[v,i]
      = if route[v,i] in CUSTOMERS then
          1 + (arrival_time[v,i] div period_length)
        else
          0
        endif
  );

constraint
  forall(v in 1..num_vehicles, i in 1..num_locations) (
    time_period_visit[v,i] <= num_time_periods
  );

/*---------------------------------------------------------------------
  No Two Vehicles Serve the Same Customer Simultaneously
---------------------------------------------------------------------*/
constraint
  forall(v1 in 1..num_vehicles, v2 in 1..num_vehicles where v1 < v2) (
    forall(i in 1..num_locations, j in 1..num_locations) (
      let {
        var int: loc1 = route[v1, i],
        var int: loc2 = route[v2, j]
      } in
      (loc1 in CUSTOMERS /\ loc2 in CUSTOMERS /\ loc1 = loc2) ->
      (
         arrival_time[v1, i] + service_time[loc1] <= arrival_time[v2, j]
         \/
         arrival_time[v2, j] + service_time[loc2] <= arrival_time[v1, i]
      )
    )
  );

/*---------------------------------------------------------------------
 Prevent the patrols to visit the depot
---------------------------------------------------------------------*/
constraint
  forall(v in 1..num_vehicles) (
    forall(i in 1..route_length[v]) (
      route[v,i] != depot
    )
  );

/*---------------------------------------------------------------------
  BASELINE-ONLY constraints (not in patrol_routing.mzn).

  Without an objective, the easiest feasible solution is "make one visit
  at t = 0 and park". These two constraints force each vehicle to keep
  patrolling for the whole episode, like a real uninformed patrol:
    - no idle waiting at locations;
    - the last visit must fall in the last time period.
  Remove them if you want the raw satisfy model.
---------------------------------------------------------------------*/
constraint
  forall(v in 1..num_vehicles, i in 1..num_locations) (
    waiting_time[v,i] = 0
  );

constraint
  forall(v in 1..num_vehicles) (
    time_period_visit[v, route_length[v]] = num_time_periods
  );

solve satisfy;

/*---------------------------------------------------------------------
  Output (same format as patrol_routing.mzn, so routing.parse_solution works)
---------------------------------------------------------------------*/
output [
    concat([
        "Vehicle " ++ show(v) ++ " Route: " ++ show([route[v, i] | i in 1..route_length[v]]) ++
        " | Arrival Times: " ++ show([arrival_time[v, i] | i in 1..route_length[v]]) ++
        " | Waiting Times: " ++ show([waiting_time[v, i] | i in 1..route_length[v]]) ++
        " | Departure Times: " ++ show([departure_time[v, i] | i in 1..route_length[v]]) ++ "\n"
        | v in 1..num_vehicles
    ])
];