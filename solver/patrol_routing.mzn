include "globals.mzn";
/*
   Your data file ("problem_data_09.dzn") should define:
   - num_locations
   - depot
   - num_vehicles
   - num_time_periods
   - period_length
   - LOCATIONS
   - CUSTOMERS
   - travel_time[LOCATIONS, LOCATIONS]
   - service_time[LOCATIONS]
   - points[c, t] for each customer c and period t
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

% NEW: waiting_time[v, i]: how long vehicle v waits at location i (before departing)
array[1..num_vehicles, 1..(num_locations)] of var 0..maxTime: waiting_time;

% NEW: departure_time[v, i]: when vehicle v departs from location i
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

% 2. Beyond route_length[v], force depot + zero arrival/departure time + zero period
constraint
  forall(v in 1..num_vehicles, i in (route_length[v] + 1)..num_locations) (
    route[v,i] = depot /\
   % arrival_time[v,i] = 0 /\
  %  departure_time[v,i] = 0 /\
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

%%% 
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

/*---------------------------------------------------------------------
  Ensure that if we computed a nonzero period, it doesn't exceed num_time_periods
---------------------------------------------------------------------*/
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
  Subtour elimination: all locations in a route up to route_length must be unique
---------------------------------------------------------------------*/
% constraint
%   forall(v in 1..num_vehicles) (
%     alldifferent([ route[v,i] | i in 1..route_length[v] ])
%   );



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
  Objective: Maximize total points
  Each (v,i) that corresponds to a customer loc c in period tp
  yields points[c,tp].
---------------------------------------------------------------------*/
var int: total_points =
  sum(v in 1..num_vehicles, i in 1..num_locations) (
    let {
      var int: c = route[v,i],
      var int: tp = time_period_visit[v,i]
    } in
      if (c in CUSTOMERS /\ tp >= 1 /\ tp <= num_time_periods) then
        points[c, tp]
      else
        0
      endif
  );

solve maximize total_points;


/*---------------------------------------------------------------------
  Output
---------------------------------------------------------------------*/

%output [
%   "Total Points Collected: ", show(total_points), "\n\n",
%   concat([
%       "Vehicle " ++ show(v) ++ " Route: " ++ show([route[v, i] | i in 1..route_length[v]]) ++ 
%       " | Arrival Times: " ++ show([arrival_time[v, i] | i in 1..route_length[v]]) ++ "\n"
%       | v in 1..num_vehicles
%   ])];

           

output [
    %"Total Points Collected: ", show(total_points), "\n\n",
    concat([ 
        "Vehicle " ++ show(v) ++ " Route: " ++ show([route[v, i] | i in 1..route_length[v]]) ++ 
        " | Arrival Times: " ++ show([arrival_time[v, i] | i in 1..route_length[v]]) ++
        " | Waiting Times: " ++ show([waiting_time[v, i] | i in 1..route_length[v]]) ++
        " | Departure Times: " ++ show([departure_time[v, i] | i in 1..route_length[v]]) ++ "\n"
        | v in 1..num_vehicles
    ])
];
