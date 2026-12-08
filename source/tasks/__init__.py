"""Register native Cyclo tasks; BlinkMimic and InHandRotationWorldModel are selected explicitly by their CLIs."""

from mjlab.utils.lab_api.tasks.importer import import_packages

import_packages(__name__, ["utils", ".mdp", ".blinkmimic", ".in_hand_rotation_world_model"])
