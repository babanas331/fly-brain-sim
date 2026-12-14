"""flygym HybridTurningController ile birebir aynı yürüme kontrolcüsü; tek fark: her adımın başında gözlem
yeniden hesaplanmaz, bir önceki adımın sonundaki gözlem kullanılır (fizik durumu aynı -> sonuç aynı, kod/hizli_kontrol_test.py)."""
import numpy as np
from flygym_gymnasium.examples.locomotion import HybridTurningController


class HizliKontrolcu(HybridTurningController):
    _onbellek = None

    def reset(self, *args, **kwargs):
        obs, info = super().reset(*args, **kwargs)
        self._onbellek = obs
        return obs, info

    def step(self, action):
        """Step the simulation forward one timestep.

        Parameters
        ----------
        action : np.ndarray
            Array of shape (2,) containing descending signal encoding
            turning.
        """
        # update CPG parameters
        amps = np.repeat(np.abs(action[:, np.newaxis]), 3, axis=1).ravel()
        freqs = self.intrinsic_freqs.copy()
        freqs[:3] *= 1 if action[0] > 0 else -1
        freqs[3:] *= 1 if action[1] > 0 else -1
        self.cpg_network.intrinsic_amps = amps
        self.cpg_network.intrinsic_freqs = freqs

        # get current observation
        # bir önceki adımın sonundaki gözlem aynı fizik durumuna ait: tekrar hesaplama (birebir aynı sonuç)
        obs = self._onbellek if self._onbellek is not None else super().get_observation()

        # Retraction rule: is any leg stuck in a gap and needing to be retracted?
        leg_to_correct_retraction = self._retraction_rule_find_leg(obs)
        self._update_persistence_counter()
        persistent_retraction = self.retraction_persistence_counter > 0

        self.cpg_network.step()

        joints_angles = []
        adhesion_onoff = []
        all_net_corrections = []
        for i, leg in enumerate(self.preprogrammed_steps.legs):
            # update retraction correction amounts
            retraction_correction, is_retracted = self._update_correction_amount(
                condition=(
                    (i == leg_to_correct_retraction) or persistent_retraction[i]
                ),  # lift leg
                curr_amount=self.retraction_correction[i],
                correction_rates=self.correction_rates["retraction"],
                viz_segment=f"{leg}Tibia" if self.draw_corrections else None,
            )
            self.retraction_correction[i] = retraction_correction

            # update stumbling correction amounts
            self.stumbling_correction[i], is_stumbling = self._update_correction_amount(
                condition=self._stumbling_rule_check_condition(obs, leg),
                curr_amount=self.stumbling_correction[i],
                correction_rates=self.correction_rates["stumbling"],
                viz_segment=(
                    f"{leg}Femur"
                    if self.draw_corrections and retraction_correction <= 0
                    else None
                ),
            )

            # get net correction amount
            net_correction, reset_stumbling = self._get_net_correction(
                self.retraction_correction[i], self.stumbling_correction[i]
            )
            if reset_stumbling:
                self.stumbling_correction[i] = 0.0

            net_correction = np.clip(net_correction, 0, self.max_increment)
            if leg[0] == "R":
                net_correction *= self.right_leg_inversion[i]

            net_correction *= self.phasic_multiplier[leg](
                self.cpg_network.curr_phases[i] % (2 * np.pi)
            )

            # get target angles from CPGs and apply correction
            my_joints_angles = self.preprogrammed_steps.get_joint_angles(
                leg,
                self.cpg_network.curr_phases[i],
                self.cpg_network.curr_magnitudes[i],
            )
            my_joints_angles += net_correction * self.correction_vectors[leg[1]]
            joints_angles.append(my_joints_angles)

            all_net_corrections.append(net_correction)

            # get adhesion on/off signal
            my_adhesion_onoff = self.preprogrammed_steps.get_adhesion_onoff(
                leg, self.cpg_network.curr_phases[i]
            )

            # No adhesion in stumbling or retracted
            adhesion_onoff.append(my_adhesion_onoff)

        action = {
            "joints": np.array(np.concatenate(joints_angles)),
            "adhesion": np.array(adhesion_onoff).astype(int),
        }
        obs, reward, terminated, truncated, info = super(HybridTurningController, self).step(action)
        self._onbellek = obs
        info["net_corrections"] = np.array(all_net_corrections)
        info.update(action)  # add lower-level action to info
        return obs, reward, terminated, truncated, info
