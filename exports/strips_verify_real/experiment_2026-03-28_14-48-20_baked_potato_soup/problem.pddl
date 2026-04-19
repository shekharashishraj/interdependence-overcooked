(define (problem experiment_2026-03-28_14-48-20_baked_potato_soup)
  (:domain collab-overcooked-strips)
  (:objects
    a0 a1 - agent
    potato_001 potato_slices_001 dish_001 baked_potato_slices_001 filled_dish_001 - item
    chopping_board0 oven0 pot0 - utensil
    counter_slot1 - counter_slot
    ingredient_dispenser dish_dispenser - dispenser
  )
  (:init
    (handempty a0)
    (handempty a1)
    (slot-clear counter_slot1)
  )
  (:goal
    (and
      (delivered filled_dish_001)
    )
  )
)