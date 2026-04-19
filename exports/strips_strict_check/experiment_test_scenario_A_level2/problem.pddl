(define (problem experiment_test_scenario_A_level2)
  (:domain collab-overcooked-strips)
  (:objects
    a0 a1 - agent
    corn_001 dish_001 corn_slices_001 boiled_corn_slices_001 - item
    cutting_board0 pot0 - utensil
    counter_slot1 - counter_slot
    ingredient_dispenser dish_dispenser - dispenser
  )
  (:init
    (handempty a0)
    (handempty a1)
    (slot-clear counter_slot1)
    (utensil-empty cutting_board0)
    (utensil-empty pot0)
  )
  (:goal
    (and
      (delivered boiled_corn_slices_001)
    )
  )
)