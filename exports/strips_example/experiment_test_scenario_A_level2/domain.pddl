(define (domain collab-overcooked-strips)
  (:requirements :strips :typing)
  (:types
    agent item utensil counter_slot dispenser
  )
  (:predicates
    (handempty ?a - agent)
    (holding ?a - agent ?o - item)
    (counter-at ?o - item ?s - counter_slot)
    (slot-clear ?s - counter_slot)
    (in-utensil ?o - item ?u - utensil)
    (utensil-empty ?u - utensil)
    (delivered ?o - item)
  )

  (:action pickup-from-dispenser
    :parameters (?a - agent ?o - item ?d - dispenser)
    :precondition (and
      (handempty ?a)
    )
    :effect (and
      (not (handempty ?a))
      (holding ?a ?o)
    )
  )

  (:action place-on-counter
    :parameters (?a - agent ?o - item ?s - counter_slot)
    :precondition (and
      (holding ?a ?o)
      (slot-clear ?s)
    )
    :effect (and
      (not (holding ?a ?o))
      (handempty ?a)
      (not (slot-clear ?s))
      (counter-at ?o ?s)
    )
  )

  (:action pickup-from-counter
    :parameters (?a - agent ?o - item ?s - counter_slot)
    :precondition (and
      (handempty ?a)
      (counter-at ?o ?s)
    )
    :effect (and
      (not (handempty ?a))
      (holding ?a ?o)
      (not (counter-at ?o ?s))
      (slot-clear ?s)
    )
  )

  (:action put-in-utensil
    :parameters (?a - agent ?o - item ?u - utensil)
    :precondition (and
      (holding ?a ?o)
      (utensil-empty ?u)
    )
    :effect (and
      (not (holding ?a ?o))
      (handempty ?a)
      (not (utensil-empty ?u))
      (in-utensil ?o ?u)
    )
  )

  (:action pickup-from-utensil
    :parameters (?a - agent ?source - item ?target - item ?u - utensil)
    :precondition (and
      (handempty ?a)
      (in-utensil ?source ?u)
    )
    :effect (and
      (not (handempty ?a))
      (holding ?a ?target)
      (not (in-utensil ?source ?u))
      (utensil-empty ?u)
    )
  )

  (:action recover-pickup-from-utensil
    :parameters (?a - agent ?target - item ?u - utensil)
    :precondition (and
      (handempty ?a)
      (utensil-empty ?u)
    )
    :effect (and
      (not (handempty ?a))
      (holding ?a ?target)
    )
  )

  (:action cook-utensil
    :parameters (?a - agent ?u - utensil ?o - item)
    :precondition (and
      (in-utensil ?o ?u)
    )
    :effect (and)
  )

  (:action bake-utensil
    :parameters (?a - agent ?u - utensil ?o - item)
    :precondition (and
      (in-utensil ?o ?u)
    )
    :effect (and)
  )

  (:action cut-utensil
    :parameters (?a - agent ?u - utensil ?o - item)
    :precondition (and
      (in-utensil ?o ?u)
    )
    :effect (and)
  )

  (:action stir-utensil
    :parameters (?a - agent ?u - utensil ?o - item)
    :precondition (and
      (in-utensil ?o ?u)
    )
    :effect (and)
  )

  (:action fill-dish-from-utensil
    :parameters (?a - agent ?dish - item ?food - item ?output - item ?u - utensil)
    :precondition (and
      (holding ?a ?dish)
      (in-utensil ?food ?u)
    )
    :effect (and
      (not (holding ?a ?dish))
      (not (in-utensil ?food ?u))
      (utensil-empty ?u)
      (holding ?a ?output)
    )
  )

  (:action deliver
    :parameters (?a - agent ?o - item)
    :precondition (and
      (holding ?a ?o)
    )
    :effect (and
      (not (holding ?a ?o))
      (handempty ?a)
      (delivered ?o)
    )
  )

  (:action noop
    :parameters (?a - agent)
    :precondition (and)
    :effect (and)
  )
)
