"""Keep native MJCF contact distances when constructing a MuJoCo-Warp model."""

from functools import lru_cache

import mujoco
import mujoco_warp as mjw
import numpy as np
import warp as wp


@lru_cache
def warp_uses_legacy_gap(device_alias):
    """Probe inclusion margin once per device, since the packages version independently."""
    probe = mujoco.MjModel.from_xml_string("""
    <mujoco>
      <worldbody>
        <geom type="plane" size="1 1 .1"/>
        <body pos="0 0 .0495">
          <freejoint/>
          <geom type="sphere" size=".05" margin=".001" gap=".001"/>
        </body>
      </worldbody>
    </mujoco>
    """)
    native = mujoco.MjData(probe)
    mujoco.mj_forward(probe,native)
    with wp.ScopedDevice(device_alias):
        model = mjw.put_model(probe)
        data = mjw.put_data(probe,mujoco.MjData(probe),nworld=1,nconmax=4,njmax=16)
        mjw.forward(model,data)
        if native.ncon != 1 or int(data.nacon.numpy()[0]) != 1:
            raise RuntimeError("Cannot identify native and Warp contact-gap semantics")
        native_margin = native.contact[0].includemargin
        warp_margin = float(data.contact.includemargin.numpy()[0])
    if np.isclose(native_margin,warp_margin,atol=1e-7,rtol=0.):
        return False
    if np.isclose(native_margin-warp_margin,.001,atol=1e-7,rtol=0.):
        return True
    raise RuntimeError(f"Unexpected contact-gap semantics: MuJoCo {native_margin}, Warp {warp_margin}")


def put_contact_compatible_model(native):
    """Match the CPU detection threshold and effective contact margin."""
    model = mjw.put_model(native)
    arrays = ((model.geom_margin,model.geom_gap,native.geom_gap),
              (model.pair_margin,model.pair_gap,native.pair_gap))
    if any(np.any(gap) for _,_,gap in arrays) and warp_uses_legacy_gap(wp.get_device().alias):
        # Legacy: detect at margin and activate at margin-gap.
        # Current native: detect at margin+gap and activate at margin.
        for margin, gap, native_gap in arrays:
            if np.any(native_gap):
                margin.assign(margin.numpy()+gap.numpy())
    return model
