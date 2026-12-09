% Gym knowledge base for Task 8.
% Trimmed from my Task 4 / Task 7 gym KB to fit the task's size limits:
%   17 facts (6 requires_equipment, 10 targets, 1 member base case)
%   10 rules (9 gym rules + the recursive member clause)
% The "%% " comment above each rule is its plain-English gloss; the RAG
% retriever indexes that gloss together with the clause.

requires_equipment(bench_press, barbell).
requires_equipment(pull_up, pull_up_bar).
requires_equipment(push_up, bodyweight).
requires_equipment(bicep_curl, dumbbell).
requires_equipment(barbell_squat, barbell).
requires_equipment(plank, bodyweight).

targets(bench_press, chest).
targets(bench_press, triceps).
targets(pull_up, back).
targets(pull_up, biceps).
targets(push_up, chest).
targets(push_up, triceps).
targets(bicep_curl, biceps).
targets(barbell_squat, quadriceps).
targets(barbell_squat, glutes).
targets(plank, core).

%% E is an exercise if it is listed with some equipment.
exercise(E) :- requires_equipment(E, _).

%% A compound exercise works two or more different muscles.
compound_exercise(E) :- targets(E, M1), targets(E, M2), M1 \= M2.

%% An isolation exercise is an exercise that is not compound (works one muscle).
isolation_exercise(E) :- exercise(E), \+ compound_exercise(E).

%% muscle_workout(M, Q, E): exercise E works muscle M using equipment Q.
muscle_workout(M, Q, E) :- targets(E, M), requires_equipment(E, Q).

%% possible_exercises(E, L): exercise E can be done with the equipment in list L.
possible_exercises(E, L) :- requires_equipment(E, Q), member(Q, L).

%% A bodyweight exercise needs no equipment besides your own bodyweight.
bodyweight_exercise(E) :- requires_equipment(E, bodyweight).

%% An upper body exercise works the chest, triceps, shoulders, back or biceps.
upper_body_exercise(E) :- targets(E, M), member(M, [chest, triceps, shoulders, back, biceps]).

%% A good home workout is a compound exercise that needs only bodyweight.
home_workout(E) :- bodyweight_exercise(E), compound_exercise(E).

%% push_pull_pair(P, Q): P is a pushing (chest) exercise and Q a pulling (back) exercise.
push_pull_pair(P, Q) :- targets(P, chest), targets(Q, back).

%% member(X, L): X is an element of list L (SWI-Prolog's library predicate, defined here).
member(X, [X|_]).
member(X, [_|T]) :- member(X, T).
