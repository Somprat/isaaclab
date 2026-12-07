* Added MPC-clip tracking to the G1 ``mpc_lip`` preset. Joint, pelvis, CoM, foot
  contact-point, contact-schedule and phase targets come from the MPC clip only.
  Policy observations add leg/waist joint, pelvis-height, foot, CoM, support and
  phase errors. Soft rewards are a strong ``torso_link`` frame-origin height
  term (0.65 m), weaker pelvis-height and leg/waist joint imitation, and a torso
  upright term. The LIPM-form CoM, foot, support, swing and slip terms are kept.
  Arm joints are not MPC-tracked.
* Centered the ``mpc_lip`` leg/waist default joint pose on the MPC clip's first
  frame and added a G1 agent preset that disables random episode starts for
  ``mpc_lip``.
