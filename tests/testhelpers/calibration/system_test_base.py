import unittest
from os import path
from typing import ClassVar

import numpy as np
from mantid.api import WorkspaceGroup
from mantid.simpleapi import ConvertToDistribution, LoadRaw, LoadVesuvio, mtd

from mvesuvio.globals import FitFunction, Mode
from mvesuvio.util.calibration_helpers import EVSGlobals


class TestConstants:
    D_SPACINGS_COPPER: ClassVar[list[float]] = np.array([2.0865, 1.807, 1.278, 1.0897])
    D_SPACINGS_LEAD: ClassVar[list[float]] = np.array([1.489, 1.750, 2.475, 2.858])
    D_SPACINGS_NIOBIUM: ClassVar[list[float]] = np.array([2.3356, 1.6515, 1.3484, 1.1678])

    MASS_COPPER: ClassVar[float] = 63.546
    MASS_LEAD: ClassVar[float] = 207.19
    MASS_NIOBIUM: ClassVar[float] = 92.906

    DEFAULT_RELATIVE_TOLERANCE: ClassVar[float] = 0.1
    IGNORE_DETECTOR: ClassVar[int] = 100  # Detectors to be ignored by the system test, as specified by the user
    INVALID_DETECTOR: ClassVar[int] = 101  # Detectors identified as invalid by the script


class EVSCalibrationTest(unittest.TestCase):
    @staticmethod
    def load_ip_file(parameter_file):
        param_names = ["spectrum", "theta", "t0", "L0", "L1"]
        file_data = np.loadtxt(parameter_file, skiprows=3, usecols=[0, 2, 3, 4, 5], unpack=True)
        return dict(zip(param_names, file_data))

    def _setup_copper_test(self):
        self._mode = Mode.FOIL_OUT.value
        self._spec_range = EVSGlobals.DETECTOR_RANGE
        self._E1_fit_active = False
        self._run_range = self._load_group_ws(run_numbers=[17087, 17088], spec_range=self._spec_range)
        self._background = self._load_group_ws(run_numbers=[17086], spec_range=self._spec_range)
        self._load_e1_workspaces([17087, 17088])
        #  Mass of copper in amu
        self._mass = TestConstants.MASS_COPPER
        #  d-spacings of a copper sample
        self._d_spacings = TestConstants.D_SPACINGS_COPPER
        self._energy_estimates = np.array(EVSGlobals.ENERGY_ESTIMATE)
        self._function = FitFunction.VOIGT.value

    def _setup_lead_test(self):
        self._mode = Mode.FOIL_OUT.value
        self._spec_range = EVSGlobals.DETECTOR_RANGE
        self._E1_fit_active = False
        self._run_range = self._load_group_ws(run_numbers=[17083, 17084], spec_range=self._spec_range)
        self._background = self._load_group_ws(run_numbers=[17086], spec_range=self._spec_range)
        self._load_e1_workspaces([17083, 17084])
        #  Mass of a lead in amu
        self._mass = TestConstants.MASS_LEAD
        #  d-spacings of a lead sample
        self._d_spacings = TestConstants.D_SPACINGS_LEAD
        self._energy_estimates = np.array(EVSGlobals.ENERGY_ESTIMATE)
        self._function = FitFunction.VOIGT.value

    def _setup_niobium_test(self):
        self._mode = Mode.FOIL_OUT.value
        self._spec_range = EVSGlobals.DETECTOR_RANGE
        self._E1_fit_active = False
        self._run_range = self._load_group_ws(run_numbers=[17089, 17090, 17091], spec_range=self._spec_range)
        self._background = self._load_group_ws(run_numbers=[17086], spec_range=self._spec_range)
        self._load_e1_workspaces([17089, 17090, 17091])
        #  Mass of a lead in amu
        self._mass = TestConstants.MASS_NIOBIUM
        #  d-spacings of a lead sample
        self._d_spacings = TestConstants.D_SPACINGS_NIOBIUM
        self._energy_estimates = np.array(EVSGlobals.ENERGY_ESTIMATE)
        self._function = FitFunction.VOIGT.value

    def _setup_uranium_test(self):
        self._E1_fit_active = None
        self._function = FitFunction.GAUSSIAN.value
        self._mass = EVSGlobals.U_MASS
        self._d_spacings = []
        self._energy_estimates = np.array(EVSGlobals.U_PEAK_ENERGIES)
        self._energy_estimates.sort()

    def _load_uranium_fit_workspaces(self, samples, backgrounds, spec_range):
        self._mode = Mode.FOIL_OUT.value
        self._spec_range = spec_range
        self._run_range = self._load_group_ws(run_numbers=samples, suffix="_uranium_sample", spec_range=spec_range)
        self._background = self._load_group_ws(run_numbers=backgrounds, suffix="_uranium_background", spec_range=spec_range)

    def _load_group_ws(self, run_numbers, spec_range, suffix=""):
        group = WorkspaceGroup()

        for run in run_numbers:
            output_name = f"EVS{run}{suffix}"
            self._load_file(run, output_name, spec_range)
            group.addWorkspace(mtd[output_name])
        print("Load Successful")
        return group

    def _load_e1_workspaces(self, run_numbers):
        self._mode = Mode.SINGLE_DIFFERENCE.value
        # self._spec_range = EVSGlobals.BACKSCATTERING_RANGE
        self._backscattering_samples = self._load_group_ws(
            run_numbers=run_numbers, suffix="_back", spec_range=EVSGlobals.BACKSCATTERING_RANGE
        )
        # self._spec_range = EVSGlobals.FRONTSCATTERING_RANGE
        self._frontscattering_samples = self._load_group_ws(
            run_numbers=run_numbers, suffix="_front", spec_range=EVSGlobals.FRONTSCATTERING_RANGE
        )

    def _load_l0_workspaces(self):
        self._mode = Mode.FOIL_OUT.value
        # self._spec_range = EVSGlobals.FRONTSCATTERING_RANGE
        self._uranium_front_samples = self._load_group_ws(
            run_numbers=EVSGlobals.U_FRONTSCATTERING_SAMPLE, suffix="_u_front", spec_range=EVSGlobals.FRONTSCATTERING_RANGE
        )
        self._uranium_front_background = self._load_group_ws(
            run_numbers=EVSGlobals.U_FRONTSCATTERING_BACKGROUND, suffix="_u_front_background", spec_range=EVSGlobals.FRONTSCATTERING_RANGE
        )
        # self._spec_range = EVSGlobals.BACKSCATTERING_RANGE
        self._uranium_back_samples = self._load_group_ws(
            run_numbers=EVSGlobals.U_BACKSCATTERING_SAMPLE, suffix="_u_back", spec_range=EVSGlobals.BACKSCATTERING_RANGE
        )
        self._uranium_back_background = self._load_group_ws(
            run_numbers=EVSGlobals.U_BACKSCATTERING_BACKGROUND, suffix="_u_back_background", spec_range=EVSGlobals.BACKSCATTERING_RANGE
        )

    def _background_run_range(self):
        return None if self._E1_fit_active else self._background

    def _get_d_spacings(self):
        return [] if self._E1_fit_active else self._d_spacings

    def _load_file(self, sample_no, output_name, spec_range):
        for load_method in (self._load_file_vesuvio, self._load_file_raw):
            for prefix in ("EVS", "VESUVIO000"):
                try:
                    load_method(sample_no, output_name, prefix, spec_range)
                    return
                except RuntimeError:
                    continue
        raise RuntimeError(f"Failed to load sample {sample_no}.")

    def _load_file_vesuvio(self, sample_no, output_name, prefix, spec_range):
        print("Attempting LoadVesuvio")
        test_directory = path.dirname(path.dirname(path.dirname(__file__)))
        filename = str(path.join(test_directory, "data", "calibration", f"{prefix}{sample_no}.raw"))
        LoadVesuvio(
            Filename=filename,
            Mode=self._mode,
            OutputWorkspace=output_name,
            SpectrumList=f"{spec_range[0]:d}-{spec_range[1]:d}",
            EnableLogging=False,
        )

    def _load_file_raw(self, sample_no, output_name, prefix, spec_range):
        print("Attempting LoadRaw")
        test_directory = path.dirname(path.dirname(path.dirname(__file__)))
        filename = str(path.join(test_directory, "data", "calibration", f"{prefix}{sample_no}.raw"))
        LoadRaw(
            filename,
            OutputWorkspace=output_name,
            SpectrumMin=spec_range[0],
            SpectrumMax=spec_range[1],
            EnableLogging=False,
        )
        ConvertToDistribution(output_name, EnableLogging=False)
