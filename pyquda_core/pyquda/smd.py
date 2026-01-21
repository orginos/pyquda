from math import exp, sqrt
from random import Random
from typing import List, Optional, Union

import numpy

from pyquda_comm import getLogger, getArrayBackend
from pyquda_comm.array import arrayRandomGetState, arrayRandomSeed, arrayRandomSetState
from .field import LatticeInfo, LatticeGauge, LatticeMom, LatticeReal
from .quda import (
    QudaGaugeObservableParam,
    gaugeObservablesQuda,
    gaussMomQuda,
    loadGaugeQuda,
    saveGaugeQuda,
    momResidentQuda,
    momActionQuda,
    updateGaugeFieldQuda,
)
from .enum_quda import QudaBoolean, QudaTboundary, QudaVerbosity
from .dirac import WilsonDirac, StaggeredDirac
from .action.abstract import Action, FermionAction, StaggeredFermionAction
from .hmc import Integrator

nullptr = numpy.empty((0, 0), "<c16")


class MDBase:
    def __init__(
        self,
        latt_info: LatticeInfo,
        monomials: List[Union[Action, FermionAction, StaggeredFermionAction]],
        integrator: Integrator,
    ) -> None:
        self.latt_info = latt_info
        self.gauge_monomials: List[Action] = [
            monomial for monomial in monomials if not isinstance(monomial, FermionAction)
        ]
        self.fermion_monomials: List[FermionAction] = [
            monomial for monomial in monomials if isinstance(monomial, FermionAction)
        ]
        self.integrator = integrator
        if len(self.fermion_monomials) == 0:
            self.is_staggered = False
        else:
            self.is_staggered = isinstance(self.fermion_monomials[0], StaggeredFermionAction)
            for monomial in self.fermion_monomials[1:]:
                if self.is_staggered != isinstance(monomial, StaggeredFermionAction):
                    getLogger().critical(
                        "FermionAction and StaggeredFermionAction cannot be used at the same time", ValueError
                    )
        if not self.is_staggered:
            self._dirac = WilsonDirac(latt_info, 0, 0, 0)
        else:
            self._dirac = StaggeredDirac(latt_info, 0, 0, 0)
        self.gauge_param = self._dirac.gauge_param
        self.obs_param = QudaGaugeObservableParam()
        self.obs_param.remove_staggered_phase = QudaBoolean(self.is_staggered)
        self.gauge = LatticeGauge(latt_info)
        self.smeared = LatticeGauge(latt_info)
        self.mom = LatticeMom(latt_info)
        self.force = LatticeMom(latt_info)

    def initializeRNG(self, seed: int):
        self.random = Random(seed * self.latt_info.volume + self.latt_info.mpi_rank)
        self.random.setstate(
            (
                self.random.VERSION,
                tuple(self.random.randrange(2**32) if i < 624 else self.random.randrange(625) for i in range(625)),
                None,
            )
        )

    def initialize(self, seed: int, gauge: LatticeGauge, mom: Optional[LatticeMom] = None):
        self.initializeRNG(seed)
        self.loadGauge(gauge)
        if mom is None:
            self.loadMom(LatticeMom(gauge.latt_info))
        else:
            self.loadMom(mom)

    def setFermionVerbosity(self, verbosity: QudaVerbosity):
        for fermion_monomial in self.fermion_monomials:
            fermion_monomial.setVerbosity(verbosity)

    def loadGaugeMomSmeared(self):
        saveGaugeQuda(self.gauge.data_ptrs, self.gauge_param)
        if self.gauge_param.t_boundary == QudaTboundary.QUDA_ANTI_PERIODIC_T:
            self.gauge.setAntiPeriodicT()
        if self.is_staggered:
            self.gauge.staggeredPhase(True)
        self.gauge_param.make_resident_mom = 0
        self.gauge_param.return_result_mom = 1
        momResidentQuda(self.mom.data_ptrs, self.gauge_param)
        self.gauge_param.make_resident_mom = 1
        self.gauge_param.return_result_mom = 0

        self.smeared.data = self.gauge.data
        if self.is_staggered:
            self.smeared.staggeredPhase(False)
        if self.gauge_param.t_boundary == QudaTboundary.QUDA_ANTI_PERIODIC_T:
            self.smeared.setAntiPeriodicT()
        self.gauge_param.use_resident_gauge = 0
        loadGaugeQuda(self.smeared.data_ptrs, self.gauge_param)
        self.gauge_param.use_resident_gauge = 1
        self.force.data = 0

    def loadGaugeMom(self):
        self.mom += self.force

        self.smeared.data = self.gauge.data
        if self.is_staggered:
            self.smeared.staggeredPhase(False)
        if self.gauge_param.t_boundary == QudaTboundary.QUDA_ANTI_PERIODIC_T:
            self.smeared.setAntiPeriodicT()
        self.gauge_param.use_resident_gauge = 0
        loadGaugeQuda(self.smeared.data_ptrs, self.gauge_param)
        self.gauge_param.use_resident_gauge = 1
        momResidentQuda(self.mom.data_ptrs, self.gauge_param)

    def seed(self, state):
        seed = self.random.randrange(2**32)
        backend = getArrayBackend()
        if state is None:
            state = arrayRandomGetState(backend)
            arrayRandomSeed(seed, backend)
        else:
            arrayRandomSetState(state, backend)
        return state

    def samplePhi(self):
        state = self.seed(None)
        self.loadGaugeMomSmeared()
        for monomial in self.fermion_monomials:
            monomial.sample()
        self.loadGaugeMom()
        self.seed(state)

    def momAction(self) -> float:
        return momActionQuda(nullptr, self.gauge_param)

    def gaugeAction(self) -> float:
        action = 0.0
        for monomial in self.gauge_monomials:
            action += monomial.action()
        return action

    def fermionAction(self) -> float:
        action = 0.0
        self.loadGaugeMomSmeared()
        for monomial in self.fermion_monomials:
            action += monomial.action()
        self.loadGaugeMom()
        return action

    def gaugeForce(self, dt: float):
        for monomial in self.gauge_monomials:
            monomial.force(dt, self.force)

    def fermionForce(self, dt: float):
        self.loadGaugeMomSmeared()
        for monomial in self.fermion_monomials:
            monomial.force(dt, self.force)
        self.loadGaugeMom()

    def updateGauge(self, dt: float):
        updateGaugeFieldQuda(nullptr, nullptr, dt, False, True, self.gauge_param)

    def updateMom(self, dt: float, gauge: bool = True, fermion: bool = True):
        if gauge:
            self.gaugeForce(dt)
        if fermion:
            self.fermionForce(dt)

    def loadGauge(self, gauge: LatticeGauge):
        gauge_in = gauge.copy()
        if self.is_staggered:
            gauge_in.staggeredPhase(False)
        if self.gauge_param.t_boundary == QudaTboundary.QUDA_ANTI_PERIODIC_T:
            gauge_in.setAntiPeriodicT()
        self.gauge_param.use_resident_gauge = 0
        loadGaugeQuda(gauge_in.data_ptrs, self.gauge_param)
        self.gauge_param.use_resident_gauge = 1

    def saveGauge(self, gauge: LatticeGauge):
        saveGaugeQuda(gauge.data_ptrs, self.gauge_param)
        if self.gauge_param.t_boundary == QudaTboundary.QUDA_ANTI_PERIODIC_T:
            gauge.setAntiPeriodicT()
        if self.is_staggered:
            gauge.staggeredPhase(True)

    def loadMom(self, mom: LatticeMom):
        momResidentQuda(mom.data_ptrs, self.gauge_param)

    def saveMom(self, mom: LatticeMom):
        self.gauge_param.make_resident_mom = 0
        self.gauge_param.return_result_mom = 1
        momResidentQuda(mom.data_ptrs, self.gauge_param)
        self.gauge_param.make_resident_mom = 1
        self.gauge_param.return_result_mom = 0
        momResidentQuda(mom.data_ptrs, self.gauge_param)

    def gaussMom(self, sigma: float = 1.0):
        gaussMomQuda(self.random.randrange(2**32), sigma)

    def projectSU3(self, tol: float):
        gauge = LatticeGauge(self.latt_info)
        self.saveGauge(gauge)
        gauge.projectSU3(tol)
        self.loadGauge(gauge)

    def integrate(self, t: float, project_tol: float = 0.0):
        self.integrator.integrate(self.updateGauge, self.updateMom, t)
        if project_tol > 0.0:
            self.projectSU3(project_tol)

    def accept(self, delta_s: float):
        return self.latt_info.mpi_comm.bcast(self.random.random() < exp(min(-delta_s, 0)))

    def plaquette(self):
        self.obs_param.compute_plaquette = QudaBoolean.QUDA_BOOLEAN_TRUE
        gaugeObservablesQuda(self.obs_param)
        self.obs_param.compute_plaquette = QudaBoolean.QUDA_BOOLEAN_FALSE
        return self.obs_param.plaquette

    def polyakovLoop(self):
        self.obs_param.compute_polyakov_loop = QudaBoolean.QUDA_BOOLEAN_TRUE
        gaugeObservablesQuda(self.obs_param)
        self.obs_param.compute_polyakov_loop = QudaBoolean.QUDA_BOOLEAN_FALSE
        return self.obs_param.ploop

    def energy(self):
        self.obs_param.compute_qcharge = QudaBoolean.QUDA_BOOLEAN_TRUE
        gaugeObservablesQuda(self.obs_param)
        self.obs_param.compute_qcharge = QudaBoolean.QUDA_BOOLEAN_FALSE
        return self.obs_param.energy

    def qcharge(self):
        self.obs_param.compute_qcharge = QudaBoolean.QUDA_BOOLEAN_TRUE
        gaugeObservablesQuda(self.obs_param)
        self.obs_param.compute_qcharge = QudaBoolean.QUDA_BOOLEAN_FALSE
        return self.obs_param.qcharge

    def qchargeDensity(self):
        qcharge_density = LatticeReal(self.latt_info)
        self.obs_param.qcharge_density = qcharge_density.data_void_ptr
        self.obs_param.compute_qcharge_density = QudaBoolean.QUDA_BOOLEAN_TRUE
        gaugeObservablesQuda(self.obs_param)
        self.obs_param.compute_qcharge_density = QudaBoolean.QUDA_BOOLEAN_TRUE
        return qcharge_density


class SMD(MDBase):
    def refreshMom(self, alpha: float):
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be in [0, 1]")
        mom_old = LatticeMom(self.latt_info)
        mom_noise = LatticeMom(self.latt_info)
        self.saveMom(mom_old)
        mom_noise.gauss(self.random.randrange(2**32), 1.0)
        mom_old *= sqrt(1.0 - alpha * alpha)
        mom_old += mom_noise * alpha
        self.loadMom(mom_old)

    def step(self, t: float, *, project_tol: float = 0.0, alpha: float = 1.0):
        self.refreshMom(alpha)
        self.samplePhi()
        self.integrate(t, project_tol)


class GHMC(MDBase):
    def refreshMom(self, alpha: float):
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be in [0, 1]")
        mom_old = LatticeMom(self.latt_info)
        mom_noise = LatticeMom(self.latt_info)
        self.saveMom(mom_old)
        mom_noise.gauss(self.random.randrange(2**32), 1.0)
        mom_old *= sqrt(1.0 - alpha * alpha)
        mom_old += mom_noise * alpha
        self.loadMom(mom_old)

    def step(self, t: float, *, project_tol: float = 0.0, alpha: float = 1.0):
        gauge = LatticeGauge(self.latt_info)
        self.saveGauge(gauge)
        self.refreshMom(alpha)
        self.samplePhi()
        energy_old = self.momAction() + self.gaugeAction() + self.fermionAction()
        self.integrate(t, project_tol)
        energy = self.momAction() + self.gaugeAction() + self.fermionAction()
        accept = self.accept(energy - energy_old)
        if not accept:
            self.loadGauge(gauge)
        return accept
