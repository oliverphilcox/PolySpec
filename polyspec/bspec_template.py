### Code for binned/template polyspectrum estimation on the full-sky. Author: Oliver Philcox (2022-2026)
## This module contains the bispectrum template estimation code

import numpy as np
import time
import os
from concurrent.futures import ThreadPoolExecutor
from collections import deque
from scipy.special import gamma, p_roots, legendre_p_all
from .base import greedy_schur
from .cython.k_integrals import *
from .cython.ideal_fisher import *
from .cython.fNL_utils import *

class BSpecTemplate():
    """
    Bispectrum estimation class for measuring the amplitudes of separable primoridal bispectrum templates. 
    We also feed in a function that applies the S^-1 operator (which is ideally beam.mask.C_l^{tot,-1}, where C_l^tot includes the beam and noise). 
    
    Inputs:
    - base: PolySpec class
    - mask: HEALPix mask applied to data. We can optionally specify a vector of three masks for [T, Q, U].
    - applySinv: function which returns S^-1 ~ P^dag Cov^{-1} in harmonic space, when applied to a given input map, where P = Mask * Beam.
    - templates: types of templates to compute e.g. [fNL-loc, fNL-eq, fNL-orth, fNL-orth2, neural-0, neural-2, binned, ..]
    - k_arr, Tl_arr: k-array, plus T- and (optionally) E-mode transfer functions for all ell. Required for all primordial templates.
    - lmin, lmax: minimum/maximum ell (inclusive)
    - ns, As, k_pivot: primordial power spectrum parameters
    - r_values, r_weights: radial sampling points and weights for 1-dimensional integrals
    - C_Tphi, C_Ephi: cross spectrum of temperature/polarization and lensing  [C^Tphi_0, C^Tphi_1, etc.]. Required if 'isw-lensing' is in templates.
    - C_lens_weight: dictionary of lensed power spectra (TT, TE, etc.). Required if 'isw-lensing' is in templates.
    - r_star, r_hor: Comoving distance to last-scattering and the horizon (default: Planck 2018 values).
    - neural_inputs: Input set of neural-network bispectrum templates (only used if "neural-0, neural-1, ..." is in templates). These must take the form ({weights_0, alpha_0, beta_0, [gamma_0]}, {weights_1, alpha_1, beta_1, [gamma_1]}, ...), where alpha/beta/gamma are functions of k and i, for i = 0 ... len(weights)-1. 
    - k_bin_edges: List of Fourier-bin edges for the binned estimator: (k_1, k_2, k_3, ...). If specified, "binned" should be in templates.
    - k_triplet_ids: List of {bin1, bin2, bin3, bin-id}. If specified, "binned" should be in templates.
    """
    def __init__(self, base, mask, applySinv, templates, lmin, lmax,  k_arr=[], Tl_arr=[], r_arr=[], ns=0.96, As=2.1e-9, k_pivot=0.05, r_values = [], r_weights = {}, C_Tphi=[], C_Ephi=[], C_lens_weight = {}, r_star=None, r_hor=None, neural_inputs=None, k_bin_edges=None, k_triplet_ids=None):
        # Read in attributes
        self.base = base
        self.mask = mask
        self.applySinv = applySinv
        self.pol = self.base.pol
        self.templates = templates
        self.k_arr = k_arr
        self.lmin = lmin
        self.lmax = lmax
        self.ns = ns
        self.As = As
        self.k_pivot = k_pivot
        self.neural_inputs = neural_inputs
        self.k_bin_edges = k_bin_edges
        self.k_triplet_ids = k_triplet_ids
        
        # Create primordial power spectrum function
        print("Primordial Spectrum: n_s = %.2f, A_s = %.2e, k_pivot = %.2f"%(self.ns, self.As, self.k_pivot));
        self.Pzeta = lambda k: 2.*np.pi**2./k**3*self.As*(k/self.k_pivot)**(self.ns-1)
        
        # Check ell ranges
        assert self.lmax<=base.lmax, "Maximum l can't be larger than HEALPix resolution!"
        assert self.lmin>=2, "Minimum l can't be less than 2"
        if self.lmax>(base.lmax+1)*2/3: print("## Caution: Maximum l is greater than (2/3)*HEALPix-lmax; this might cause boundary effects.")
        
        # Compute filters for ell range of interest
        self.lfilt = (self.base.l_arr>=self.lmin)&(self.base.l_arr<=self.lmax)
        self.ls, self.ms = self.base.l_arr[self.lfilt], self.base.m_arr[self.lfilt]
        self.m_weight = np.asarray(self.base.m_weight[self.lfilt],order='C')
        self.Cinv = np.asarray(self.base.inv_Cl_tot_lm_mat[:,:,self.lfilt],order='C')
        
        # Define beam (in our ell-range)
        self.beam_lm = np.asarray(self.base.beam_lm)[:,self.lfilt]
        
        # Print ell ranges
        print("l-range: %s"%[self.lmin,self.lmax])
        
        # Print polarizations
        if self.pol:
            print("Polarizations: ['T', 'E']")
        else:
            print("Polarizations: ['T']")
        
        # Configure template parameters and limits
        self._configure_templates(templates, C_Tphi, C_Ephi, C_lens_weight)
        
        # Check mask properties
        if not (type(mask)==float or type(mask)==int):
            if len(mask)==1 or len(mask)==3:
                assert len(mask[0])==self.base.Npix, f'Mask has incorrect shape: {mask.shape}'
            else:
                assert len(mask)==self.base.Npix, f'Mask has incorrect shape: {mask.shape}'
        if np.std(self.mask)<1e-12 and np.abs(np.mean(self.mask)-1)<1e-12:
            print("Mask: ones")
            self.ones_mask = True
        else:
            print("Mask: spatially varying")
            self.ones_mask = False
        
        # Define fixed points for radial sampling
        if r_star is None:
            self.r_star = 13882.607764400758 # recombination distance (Planck 2018 cosmology)
        else:
            self.r_star = r_star
        if r_hor is None:
            self.r_hor = 14163.032903769747 # horizon distance (Planck 2018 cosmology)
        else:
            self.r_hor = r_hor
        
        # Check transfer function and initialize arrays
        if self.ints_1d:
            self.Tl_arr = np.asarray(Tl_arr,dtype=np.float64,order='C')
            if not self.pol:
                assert len(self.Tl_arr)==1, "Transfer function should contain only T components"
            else:
                assert len(self.Tl_arr)==2, "Transfer function should contain both T and E components"
            assert len(self.Tl_arr[0])>=self.lmax+1, "Transfer function must contain all ell modes of interest"
            assert self.Tl_arr[0][:2].sum()==0., "Transfer function should return zero for ell = 0, 1"
            assert len(self.Tl_arr[0][0])==len(k_arr), "Transfer function must be computed on the input k-grid"
            if self.pol: assert self.Tl_arr[1][:2].sum()==0., "Transfer function should return zero for ell = 0, 1"
        
        # Initialize timers
        self.timers = {x: 0. for x in ['precomputation','numerator','fisher','optimization','analytic_fisher',
                                       'fish_grfs', 'fish_outer', 'fish_deriv', 'fish_products',
                                       'Sinv','Ainv','map_transforms','fNL_summation','lensing_summation']}
        self.base.time_sht = 0.
        
        # Check sampling points
        if len(r_values)==0 and self.ints_1d:
            print("# No input radial sampling points supplied; these can be computed with the optimize_radial_sampling_1d() function\n") 
            self.N_r = 0
        elif self.ints_1d:
            print("Reading in precomputed radial integration points")
            
            assert len(r_values)>0, "Must supply radial sampling points!"
            for t in templates:
                if (t in self.all_templates_1d) or ('neural' in t):
                    assert t in r_weights.keys(), "Must supply weight for template %s"%t
            self.r_arr = r_values
            self.N_r = len(self.r_arr)
            self.r_weights = r_weights
        else:
            self.N_r = 0
        
        # Precompute k-space integrals if r arrays have been supplied
        if self.N_r>0:
            self._prepare_templates(self.ints_1d)
            
    ### UTILITY FUNCTIONS
    def _configure_templates(self, templates, C_Tphi, C_Ephi, C_lens_weight):
        """Check input templates and log which quantities to compute."""
        
        # Check correct templates are being used and print them
        self.all_templates_1d = ['fNL-loc','fNL-eq','fNL-orth','fNL-orth2','binned']
        self.all_templates = self.all_templates_1d+['isw-lensing']
        ii = 0
        neural_inds = []
        for t in templates:
            ii += 1
            if 'neural' in t:
                neural_inds.append(int(t.split('-')[1]))
            else:   
                assert t in self.all_templates, "Unknown template %s supplied!"%t
        print("Templates: %s"%templates)
        
        def _merge_dict(d1,d2):
            """Merge dictionaries and drop duplicates"""
            for key in d2.keys():
                if key in d1.keys():
                    new_list = []
                    for item in d2[key]:
                        if item not in new_list: new_list.append(item)
                    for item in d1[key]:
                        if item not in new_list: new_list.append(item)
                    d1[key] = new_list
                else:
                    new_list = []
                    for item in d2[key]:
                        if item not in new_list: new_list.append(item)
                    d1[key] = new_list
        
        # Store list of quantities to compute
        self.ints_1d = False
        self.to_compute = []
        
        # Check which integrals to compute
        if 'fNL-loc' in templates:
            self.to_compute.append(['f_m1','f_p2'])
            self.ints_1d = True
        
        if 'fNL-eq' in templates:
            self.to_compute.append(['f_m1','f_p0','f_p1','f_p2'])
            self.ints_1d = True
        
        if 'fNL-orth' in templates:
            self.to_compute.append(['f_m1','f_p0','f_p1','f_p2'])
            self.ints_1d = True
        
        if 'fNL-orth2' in templates:
            self.to_compute.append(['f_m2','f_m1','f_p0','f_p1','f_p2','f_p3','f_p4'])
            self.ints_1d = True
        
        if 'binned' in templates:
            # Check inputs
            assert self.k_bin_edges is not None, "Must specify k-bin-edges to use the binned estimator!"
            assert self.k_triplet_ids is not None, "Must specify k-triplet-ids to use the binned estimator!"
            assert self.k_bin_edges.min() >= self.k_arr.min(), "Must supply transfer function down to minimum bin edge"
            assert self.k_bin_edges.max() <= self.k_arr.max(), "Must supply transfer function up to maximum bin edge"
            assert len(self.k_triplet_ids.shape)==2, "k-triplet-ids must be a 2D array of {bin1, bin2, bin3, bin-id}"
            assert (self.k_bin_edges == np.sort(self.k_bin_edges)).all(), "k-bin-edges must be ordered"
            assert len(self.k_bin_edges) == len(np.unique(self.k_bin_edges)), "k-bin-edges must not contain duplicate values"
            assert len(np.unique(self.k_triplet_ids[:,:3]))==len(self.k_bin_edges)-1, "k-triplet-ids must contain all bins in k-bin-edges"
            assert (self.k_triplet_ids[:,0]<=self.k_triplet_ids[:,1]).all() and (self.k_triplet_ids[:,1]<=self.k_triplet_ids[:,2]).all(), "k-triplet-ids should be ordered"
            self.k_triplet_ids = np.asarray(self.k_triplet_ids)
            self.to_compute.append(['f_bin'])
            self.ints_1d = True
            self.nbin1d = len(self.k_bin_edges)-1
            self.k_bin_means = np.sqrt(self.k_bin_edges[1:]*self.k_bin_edges[:-1])
            
            # Define the binning and degeneracy
            self.nbin3d = len(self.k_triplet_ids)
            self.bin_degeneracy = np.zeros(len(self.k_triplet_ids))
            self.unique_bin_ids = np.unique(self.k_triplet_ids[:,3])
            self.n_binned = len(self.unique_bin_ids)
            for i in range(self.nbin3d):
                ibin, jbin, kbin = self.k_triplet_ids[i,:3]

                # Check triangle conditions (the bin cube must intersect the triangle region)
                if not (self.k_bin_edges[kbin]<(self.k_bin_edges[ibin+1]+self.k_bin_edges[jbin+1])*(1-1e-8)):
                    raise Exception("Configuration %d with indices (%d,%d,%d) doesn't satisfy the triangle condition!"%(i,ibin,jbin,kbin))
                    
                if ibin==jbin and jbin==kbin:
                    self.bin_degeneracy[i] = 6
                elif ibin==jbin:
                    self.bin_degeneracy[i] = 2
                elif jbin==kbin:
                    self.bin_degeneracy[i] = 2
                else:
                    self.bin_degeneracy[i] = 1
            print("Using %d Fourier-space bins and %d unique shape bins"%(self.nbin3d,self.n_binned))
        else:
            self.n_binned = 0
    
        if np.any(['neural' in t for t in templates]):
            # Check inputs
            self.neural_inds = neural_inds
            assert self.neural_inputs is not None, "Must supply neural network inputs!"
            assert len(self.neural_inputs)==len(self.neural_inds), "Must supply one set of neural network inputs per template"
            for i in range(len(self.neural_inds)):
                n = self.neural_inds[i]
                assert len(self.neural_inputs[i]) in [3, 4], "Neural-%d network inputs must be of the form (weights, alpha, beta) or (weights, alpha, beta, gamma)"%n
            neural_weights = {self.neural_inds[i]: self.neural_inputs[i][0] for i in range(len(self.neural_inds))}
            for n in self.neural_inds:
                if len(neural_weights[n].shape)==2:
                    if neural_weights[n].shape[1]==1:
                        neural_weights[n] = neural_weights[n].ravel()
                    else:
                        raise Exception("Unknown neural-%d weight shape %s supplied!"%(n,neural_weights[n].shape))
            self.neural_weights = {n: np.asarray(neural_weights[n],dtype=np.float64,order='C') for n in self.neural_inds}
            self.neural_terms = {n: len(self.neural_weights[n]) for n in self.neural_inds}
            self.neural_cyclic = {}
            for i in range(len(self.neural_inds)):
                n = self.neural_inds[i]
                if len(self.neural_inputs[i]) == 3:
                    self.neural_cyclic[n] = True
                    print("Neural-%d: using a cyclic network input with %d terms"%(n,self.neural_terms[n]))
                else:
                    self.neural_cyclic[n] = False
                    print("Neural-%d: Using an input with %d terms"%(n,self.neural_terms[n]))
            self.ints_1d = True
        if 'isw-lensing' in templates:
            # Check inputs
            assert len(C_Tphi)>0, "Must supply temperature-lensing cross spectrum!"
            assert len(C_Tphi)>=self.lmax+1, "Must specify C^T-phi(l) up to at least lmax."
            if self.pol:
                assert len(C_Ephi)>0, "Must supply polarization-lensing cross spectrum!"
                assert len(C_Ephi)>=self.lmax+1, "Must specify C^E-phi(l) up to at least lmax."
            if not self.pol:
                assert 'TT' in C_lens_weight.keys(), "Must specify lensed TT power spectrum!"
                assert len(C_lens_weight['TT'])>=self.lmax+1, "Must specify C_lens_weight['TT'](l) up to at least lmax."
            else:
                assert 'TE' in C_lens_weight.keys(), "Must specify lensed TE power spectrum!"
                assert 'EE' in C_lens_weight.keys(), "Must specify lensed EE power spectrum!"
                assert 'BB' in C_lens_weight.keys(), "Must specify lensed BB power spectrum!"
                for k in C_lens_weight.keys():
                    assert len(C_lens_weight[k])>=self.lmax+1, "Must specify C_lens_weight(l) up to at least lmax."
                    
            # Reshape and store
            self.C_Tphi = C_Tphi[:self.lmax+1]
            if self.pol: self.C_Ephi = C_Ephi[:self.lmax+1]
            self.C_lens_weight = {k: C_lens_weight[k][:self.lmax+1] for k in C_lens_weight.keys()}
            self.to_compute.append(['u','v','v-isw'])
        
        # Identify unique components 
        if len(self.to_compute)>0:
            self.to_compute = np.unique(np.concatenate(self.to_compute))
        
        # Create filtering for minimum ls
        self.lminfilt = self.base.l_arr[self.base.l_arr<=self.lmax]>=self.lmin

        # Define array sizes
        if self.n_binned==0:
            self.total_size = len(self.templates)
        else:
            self.total_size = len(self.templates)-1+self.n_binned
        
    def report_timings(self):
        """Report timings for various steps of the computation."""
        print("\n## Timings ##\n")
        
        print("Precomputation: %.2fs"%self.timers['precomputation'])
        if self.timers['numerator']!=0:
            print("Numerator: %.2fs"%self.timers['numerator'])
        if self.timers['fisher']!=0:
            print("Fisher: %.2fs"%self.timers['fisher'])
        if self.timers['optimization']!=0:
            print("Optimization: %.2fs"%self.timers['optimization'])
        
        print("\n# Timing Breakdown")
        if self.timers['Sinv']!=0:
            print("S^-1 filtering: %.2fs"%self.timers['Sinv'])
        if self.timers['map_transforms']!=0:
            print("1-field transforms: %.2fs"%self.timers['map_transforms'])
        if self.timers['numerator']!=0:
            if np.any([('fNL' in t) for t in self.templates]):
                print("fNL -- 3-field summation: %.2fs"%self.timers['fNL_summation'])
            if 'isw-lensing' in self.templates:
                print("Lensing -- 3-field summation: %.2fs"%self.timers['lensing_summation'])
        if (self.timers['fisher']!=0 or self.timers['optimization']!=0):
            if self.timers['analytic_fisher']!=0:
                print("Analytic Fisher Matrices: %.2fs"%self.timers['analytic_fisher'])
            if self.timers['fish_grfs']!=0:
                print("Fisher -- creating GRFs: %.2fs"%self.timers['fish_grfs'])
            if self.timers['Ainv']!=0:
                print("Fisher -- A^-1 filtering: %.2fs"%self.timers['Ainv'])
            print("Fisher -- 3-field derivatives: %.2fs"%self.timers['fish_deriv'])
            print("Outer product: %.2fs"%self.timers['fish_outer'])  
            
        print("\n## Harmonic Transforms ##")
        print("Forward: %d"%self.base.n_SHTs_forward)
        print("Reverse: %d"%self.base.n_SHTs_reverse)
        print("Time: %.2fs"%self.base.time_sht)
        print("\n")
        
    def reset_timings(self):
        """Reset all the timers to zero."""
        for f in self.timers.keys():
            self.timers[f] = 0.
        self.base.n_SHTs_forward = 0
        self.base.n_SHTs_reverse = 0
        self.base.time_sht = 0.
    
    def _timer_func(counter):
        """Decorator to compute the executation time of a function and add it to a counter."""
        def _timer_func_int(func): 
            def wrap_func(self,*args, **kwargs): 
                t1 = time.time() 
                result = func(self,*args, **kwargs)
                t2 = time.time() 
                self.timers[counter] += t2-t1
                return result 
            return wrap_func 
        return _timer_func_int
        
    @_timer_func('precomputation')
    def _prepare_templates(self, ints_1d=True):
        """Compute necessary k-integrals over the transfer functions for template estimation.

        This fills arrays such as flXs_m1 and flXs_p2 arrays. Note that values outside the desired ell & field range will be set to zero.
        """
        # Print dimensions of k and r
        print("N_k: %d"%len(self.k_arr))
        if ints_1d: print("N_r: %d"%self.N_r)
        
        # Clear saved quantities, if necessary
        if hasattr(self, 't0_num'): delattr(self, 't0_num')
        if ints_1d:
            if hasattr(self, 'flXs_m2'): delattr(self, 'flXs_m2')
            if hasattr(self, 'flXs_m1'): delattr(self, 'flXs_m1')
            if hasattr(self, 'flXs_p0'): delattr(self, 'flXs_p0')
            if hasattr(self, 'flXs_p1'): delattr(self, 'flXs_p1')
            if hasattr(self, 'flXs_p2'): delattr(self, 'flXs_p2')
            if hasattr(self, 'flXs_p3'): delattr(self, 'flXs_p3')
            if hasattr(self, 'flXs_p4'): delattr(self, 'flXs_p4')
            if hasattr(self, 'flXs_bin'): delattr(self, 'flXs_bin')
            if hasattr(self, 'alpha_lXs'): delattr(self, 'alpha_lXs')
            if hasattr(self, 'beta_lXs'): delattr(self, 'beta_lXs')
            if hasattr(self, 'gamma_lXs'): delattr(self, 'gamma_lXs')
            
        # Precompute all spherical Bessel functions on a regular grid
        print("Precomputing Bessel functions")
        max_kr = max(self.k_arr)*max(self.r_arr)
        
        x_arr = list(np.arange(0,self.lmax*2,0.01))+list(np.arange(self.lmax*2,max_kr,0.1))
        x_arr = np.asarray(x_arr,dtype=np.float64)
        
        # Compute Bessel function in range of interest in Cython
        jlxs = np.zeros((self.lmax-self.lmin+1,len(x_arr)),dtype=np.float64,order='C')
        compute_bessel(x_arr,self.lmin,self.lmax,jlxs,self.base.nthreads)
        if np.isnan(jlxs).any(): raise Exception("Spherical Bessel calculation failed!")
        
        # Interpolate to the values of interest
        print("Interpolating Bessel functions")
        if ints_1d:
            jlkr = interpolate_jlkr(x_arr, self.k_arr, self.r_arr, jlxs, self.base.nthreads)

        # Set up arrays
        Pzeta_arr = self.Pzeta(self.k_arr)
        
        if 'f_m2' in self.to_compute and ints_1d:
            
            # Compute integrals in Cython
            print("Computing f_l^X(r,-2) integrals")
            self.flXs_m2 = np.zeros((self.lmax+1,1+2*self.pol,self.N_r),dtype=np.float64,order='C')
            p_integral_general(self.k_arr, Pzeta_arr, (2.+2.)/3., self.Tl_arr, jlkr, self.lmin, self.lmax, self.base.nthreads, self.flXs_m2)
            
        if 'f_m1' in self.to_compute and ints_1d:
            
            # Compute integrals in Cython
            print("Computing f_l^X(r,-1) integrals")
            self.flXs_m1 = np.zeros((self.lmax+1,1+2*self.pol,self.N_r),dtype=np.float64,order='C')
            p_integral(self.k_arr, Pzeta_arr, self.Tl_arr, jlkr, self.lmin, self.lmax, self.base.nthreads, self.flXs_m1)
            
        if 'f_p0' in self.to_compute and ints_1d:
            
            # Compute integrals in Cython
            print("Computing f_l^X(r,0) integrals")
            self.flXs_p0 = np.zeros((self.lmax+1,1+2*self.pol,self.N_r),dtype=np.float64,order='C')
            p_integral_general(self.k_arr, Pzeta_arr, (2.-0.)/3., self.Tl_arr, jlkr, self.lmin, self.lmax, self.base.nthreads, self.flXs_p0)
        
        if 'f_p1' in self.to_compute and ints_1d:
            
            # Compute integrals in Cython
            print("Computing f_l^X(r,+1) integrals")
            self.flXs_p1 = np.zeros((self.lmax+1,1+2*self.pol,self.N_r),dtype=np.float64,order='C')
            p_integral_general(self.k_arr, Pzeta_arr, (2.-1.)/3, self.Tl_arr, jlkr, self.lmin, self.lmax, self.base.nthreads, self.flXs_p1)
            
        if 'f_p2' in self.to_compute and ints_1d:
            
            # Compute integrals in Cython
            print("Computing f_l^X(r,+2) integrals")
            self.flXs_p2 = np.zeros((self.lmax+1,1+2*self.pol,self.N_r),dtype=np.float64,order='C')
            q_integral(self.k_arr, self.Tl_arr, jlkr, self.lmin, self.lmax, self.base.nthreads, self.flXs_p2)
            
        if 'f_p3' in self.to_compute and ints_1d:
            
            # Compute integrals in Cython
            print("Computing f_l^X(r,+3) integrals")
            self.flXs_p3 = np.zeros((self.lmax+1,1+2*self.pol,self.N_r),dtype=np.float64,order='C')
            p_integral_general(self.k_arr, Pzeta_arr, (2.-3.)/3, self.Tl_arr, jlkr, self.lmin, self.lmax, self.base.nthreads, self.flXs_p3)
            
        if 'f_p4' in self.to_compute and ints_1d:
            
            # Compute integrals in Cython
            print("Computing f_l^X(r,+4) integrals")
            self.flXs_p4 = np.zeros((self.lmax+1,1+2*self.pol,self.N_r),dtype=np.float64,order='C')
            p_integral_general(self.k_arr, Pzeta_arr, (2.-4.)/3, self.Tl_arr, jlkr, self.lmin, self.lmax, self.base.nthreads, self.flXs_p4)

        if 'f_bin' in self.to_compute and ints_1d:
            
            # Compute integrals in Cython
            print("Computing f_l^{X,a}(r) integrals")
            self.flXs_bin = np.zeros((self.lmax+1,1+2*self.pol,self.N_r,self.nbin1d),dtype=np.float64,order='C')
            p_integral_bin(self.k_arr, Pzeta_arr, np.asarray(self.k_bin_edges, dtype=np.float64, order='C'), self.Tl_arr, jlkr, self.lmin, self.lmax, self.base.nthreads, self.flXs_bin)
        
        if self.neural_inputs is not None:
            
            # Compute neural integrals in Cython
            self.alpha_lXs, self.beta_lXs, self.gamma_lXs = {},{},{}
            for j,n in enumerate(self.neural_inds):
                self.alpha_lXs[n] = np.zeros((self.neural_terms[n],self.lmax+1,1+2*self.pol,self.N_r),dtype=np.float64,order='C')
                self.beta_lXs[n]  = np.zeros((self.neural_terms[n],self.lmax+1,1+2*self.pol,self.N_r),dtype=np.float64,order='C')
                if not self.neural_cyclic[n]:
                    self.gamma_lXs[n] = np.zeros((self.neural_terms[n],self.lmax+1,1+2*self.pol,self.N_r),dtype=np.float64,order='C')
                print("Computing f_l^X[alpha_%d,beta_%d,gamma_%d](r) integrals"%(n,n,n))
                for i in range(self.neural_terms[n]):
                    alphas = np.asarray(np.ravel([self.neural_inputs[j][1](np.float32(kk),i) for kk in self.k_arr]), dtype=np.float64)
                    betas = np.asarray(np.ravel([self.neural_inputs[j][2](np.float32(kk),i) for kk in self.k_arr]), dtype=np.float64)
                    f_integral(self.k_arr, alphas, Pzeta_arr, self.Tl_arr, jlkr, self.lmin, self.lmax, self.base.nthreads, self.alpha_lXs[n][i])
                    f_integral(self.k_arr, betas, Pzeta_arr, self.Tl_arr, jlkr, self.lmin, self.lmax, self.base.nthreads, self.beta_lXs[n][i])
                    if not self.neural_cyclic[n]:
                        gammas = np.asarray(np.ravel([self.neural_inputs[j][3](np.float32(kk),i) for kk in self.k_arr]), dtype=np.float64)
                        f_integral(self.k_arr, gammas, Pzeta_arr, self.Tl_arr, jlkr, self.lmin, self.lmax, self.base.nthreads, self.gamma_lXs[n][i])
            
        if ints_1d: del jlkr
        
        # Define Cython utility class
        self.utils = fNL_utils(self.base.nthreads, self.N_r, self.base.l_arr.astype(np.int32),self.base.m_arr.astype(np.int32),
                                self.ls.astype(np.int32), self.ms.astype(np.int32))            
        
        print("Precomputation complete")
        
    ### MAP TRANSFORMATIONS
    @_timer_func('map_transforms')
    def _compute_weighted_maps(self, h_lm_filt, flX_arr, spin=0):
        """
        Compute [Sum_lm {}_sY_lm(n) f_l^X(i) h_lm^X] maps for each sampling point i, given the relevant weightings. 
        These are used in the bispectrum numerators and Fisher matrices.
        """
        if not (hasattr(self, 'r_arr') or hasattr(self, 'rtau_arr')):
            raise Exception("Radial arrays have not been computed!")
        
        # Sum over polarizations (only filling non-zero elements)
        # Note; we use Fortran-indexing for efficient memory access
        summ = np.zeros((flX_arr.shape[2], len(self.lminfilt)), order='F', dtype=np.complex128)
        summ[:, self.lminfilt] = self.utils.apply_fl_weights(flX_arr, h_lm_filt, 1.)
        
        # Compute SHTs
        if spin != 0:
            return self.base.to_map_vec(summ, output_spin=spin, lmax=self.lmax)[0]
        else:
            return self.base.to_map_vec(summ, output_spin=spin, lmax=self.lmax)
        
    @_timer_func('map_transforms')
    def _compute_weighted_maps_rings(self, h_lm_filt, flX_arr, ring_start, ring_end, summ, map_out):
        """
        Compute [Sum_lm Y_lm(n) f_l^X(i) h_lm^X] maps for each sampling point i, as in _compute_weighted_maps, but only for the pixels in HEALPix rings ring_start to ring_end-1.
        The harmonic coefficients and maps are written into the preallocated arrays summ, with shape (n_i, len(lminfilt)), and map_out, with shape (n_i, 1, >=Npix in the rings).
        """
        self.utils.apply_fl_weights_full(flX_arr, h_lm_filt, 1., summ)
        geom = self.base.ducc_geom
        self.base.n_SHTs_reverse += len(summ)
        return self.base.sht_lib.synthesis(alm=summ[:,None,:], lmax=self.lmax, spin=0, nthreads=self.base.nthreads, mmax=self.lmax, theta_interpol=False,
                                           theta=geom['theta'][ring_start:ring_end], nphi=geom['nphi'][ring_start:ring_end], phi0=geom['phi0'][ring_start:ring_end],
                                           ringstart=geom['ringstart'][ring_start:ring_end]-geom['ringstart'][ring_start], map=map_out)[:,0,:]

    def _compute_bin_maps(self, h_lm_filt, r_slice):
        """Compute the binned F maps for the radial sampling points in r_slice, with shape (nbin1d, n_r, Npix)."""
        flXs_flat = self.flXs_bin[:,:,r_slice,:].transpose(0, 1, 3, 2).reshape(self.flXs_bin.shape[0], self.flXs_bin.shape[1], -1)
        return self._compute_weighted_maps(h_lm_filt, np.ascontiguousarray(flXs_flat)).reshape(self.nbin1d, -1, self.base.Npix)

    @_timer_func('map_transforms')
    def _compute_weighted_map_single(self, h_lm_filt, flX_arr, radial_index, spin=0):
        """
        Compute [Sum_lm {}_sY_lm(n) f_l^X(i) h_lm^X] maps for a single sampling point i, given the relevant weightings. These are used in the bispectrum numerators and Fisher matrices.
        """
        if not (hasattr(self,'r_arr') or hasattr(self,'rtau_arr')):
            raise Exception("Radial arrays have not been computed!")
        
        # Sum over polarizations (only filling non-zero elements)
        summ = np.zeros((1,len(self.lminfilt)),order='C',dtype=np.complex128)
        summ[0,self.lminfilt] = self.utils.apply_fl_weight_single(flX_arr, h_lm_filt, radial_index, 1.)
        return self.base.to_map(summ, lmax=self.lmax)

    @_timer_func('map_transforms')
    def _compute_lensing_U_map(self, h_lm_filt):
        """
        Compute lensing U map from a given data vector. These are used in the ISW-lensing bispectrum numerators.
        
        The U^T map is also used in the point-source estimator. If "isw-lensing" is not in self.to_compute, we only compute U^T.
        
        We return [U^T, U^E, U^B].
        """
        
        # Output array
        U = np.zeros((1+2*self.pol,self.base.Npix),dtype=np.complex128,order='C')
        
        # Compute X = T piece for point-source + lensing estimation
        inp_lm = np.zeros(len(self.lminfilt),dtype=np.complex128)
        inp_lm[self.lminfilt] = h_lm_filt[0]
        U[0] = self.base.to_map(inp_lm[None],lmax=self.lmax)[0]
        
        # Compute X = E, B if implementing lensing estimators
        if 'isw-lensing' in self.templates:
            
            if self.pol:
            
                # Compute X = E piece
                inp_lm[self.lminfilt] = h_lm_filt[1]
                U[1] = self.base.to_map_spin(inp_lm, inp_lm, spin=2, lmax=self.lmax)[0]
                
                # Compute X = B piece
                inp_lm[self.lminfilt] = h_lm_filt[2]
                U[2] = self.base.to_map_spin(inp_lm, inp_lm, spin=2, lmax=self.lmax)[0]
                
        # Return output
        return U

    @_timer_func('map_transforms')
    def _compute_lensing_V_map(self, h_lm_filt):
        """
        Compute the lensing V^{lens,X}_{lambda} maps from a given data vector. These are used in the ISW-lensing bispectrum numerators.
        """
        
        # Output array
        V = np.zeros((1+2*self.pol,self.base.Npix),dtype=np.complex128,order='C')
            
        if not self.pol:
            # Apply C_l^{TT} filtering and compute V^T
            pref = np.sqrt(self.ls*(self.ls+1.))*self.C_lens_weight['TT'][self.ls]
            inp_lm = np.zeros(len(self.lminfilt),dtype=np.complex128)
            inp_lm[self.lminfilt] = pref*h_lm_filt[0]
            V[0] = self.base.to_map_spin(-inp_lm,inp_lm,spin=1,lmax=self.lmax)[1] # h_lm (-1)Y_lm
            del pref, inp_lm
    
        else:
            # Output array
            V = np.zeros((1+2*self.pol,self.base.Npix),dtype=np.complex128,order='C')
            
            # Spin-0, X = T
            pref = np.sqrt(self.ls*(self.ls+1.))
            wienerT = (self.C_lens_weight['TT'][self.ls]*h_lm_filt[0]+self.C_lens_weight['TE'][self.ls]*h_lm_filt[1])
            inp_lm = np.zeros(len(self.lminfilt),dtype=np.complex128)
            inp_lm[self.lminfilt] = pref*wienerT
            V[0] = self.base.to_map_spin(-inp_lm,inp_lm,spin=1,lmax=self.lmax)[1] # h_lm (-1)Y_lm
            del inp_lm
            
            # Spin-2
            pref_p = np.sqrt((self.ls+2.)*(self.ls-1.))
            pref_m = np.sqrt((self.ls-2.)*(self.ls+3.))
            wienerE = (self.C_lens_weight['TE'][self.ls]*h_lm_filt[0]+self.C_lens_weight['EE'][self.ls]*h_lm_filt[1])
            wienerB = self.C_lens_weight['BB'][self.ls]*h_lm_filt[2]
            inp_lm_re = np.zeros(len(self.lminfilt),dtype=np.complex128)
            inp_lm_im = np.zeros(len(self.lminfilt),dtype=np.complex128)
            
            # X = E,B(+)
            inp_lm_re[self.lminfilt] = pref_p*wienerE
            inp_lm_im[self.lminfilt] = 1.0j*pref_p*wienerB
            V[1] = self.base.to_map_spin(inp_lm_re+inp_lm_im,-inp_lm_re+inp_lm_im,spin=1,lmax=self.lmax)[0] # (h^R_lm + i h^I_lm)(+1)Y_lm
            
            # X = E,B(-)
            inp_lm_re[self.lminfilt] = pref_m*wienerE
            inp_lm_im[self.lminfilt] = 1.0j*pref_m*wienerB
            V[2] = self.base.to_map_spin(inp_lm_re+inp_lm_im,-inp_lm_re+inp_lm_im,spin=3,lmax=self.lmax)[0] # (h^R_lm + i h^I_lm)(+3)Y_lm
            
            del pref_p, pref_m, inp_lm_re, inp_lm_im
            
        # Return output
        return V

    @_timer_func('map_transforms')
    def _compute_isw_V_map(self, h_lm_filt):
        """
        Compute the ISW-lensing V^{ISW}_{+1} map from a given data vector. This is used in the ISW-lensing bispectrum numerators.
        """
        
        # Output array
        V = np.zeros(self.base.Npix,dtype=np.complex128,order='C')
        
        # Apply C_l^{Xphi} filtering, summing over X = T,E
        inp_lm = np.zeros(len(self.lminfilt),dtype=np.complex128)
        if not self.pol:
            inp_lm[self.lminfilt] = np.sqrt(self.ls*(self.ls+1.))*self.C_Tphi[self.ls]*h_lm_filt[0]
        else:
            inp_lm[self.lminfilt] = np.sqrt(self.ls*(self.ls+1.))*(self.C_Tphi[self.ls]*h_lm_filt[0]+self.C_Ephi[self.ls]*h_lm_filt[1])

        # Compute V_{+} map    
        V = self.base.to_map_spin(-inp_lm,inp_lm,spin=1,lmax=self.lmax)[1] # h_lm (-1)Y_lm
        
        # Return output
        return V

    def _filter_pair(self, input_maps, filtering = 'F_m1', radial_index=None):
        """Compute the processed field with a given filtering for a pair of input maps."""
        
        if   filtering=='F_m2':
            return np.asarray([self._compute_weighted_map_single(imap, self.flXs_m2, radial_index) for imap in input_maps],order='C')     
        
        elif filtering=='F_m1':
            return np.asarray([self._compute_weighted_map_single(imap, self.flXs_m1, radial_index) for imap in input_maps],order='C')     
        
        elif filtering=='F_p0':
            return np.asarray([self._compute_weighted_map_single(imap, self.flXs_p0, radial_index) for imap in input_maps],order='C')     
        
        elif filtering=='F_p1':
            return np.asarray([self._compute_weighted_map_single(imap, self.flXs_p1, radial_index) for imap in input_maps],order='C')     
        
        elif filtering=='F_p2':
            return np.asarray([self._compute_weighted_map_single(imap, self.flXs_p2, radial_index) for imap in input_maps],order='C')     
        
        elif filtering=='F_p3':
            return np.asarray([self._compute_weighted_map_single(imap, self.flXs_p3, radial_index) for imap in input_maps],order='C')     

        elif filtering=='F_p4':
            return np.asarray([self._compute_weighted_map_single(imap, self.flXs_p4, radial_index) for imap in input_maps],order='C')     

        elif filtering=='F_bin':
            return np.asarray([self._compute_weighted_maps(imap, np.asarray(self.flXs_bin[:,:,radial_index,:], order='C')) for imap in input_maps],order='C')
        
        elif filtering=='U':
            return np.asarray([self._compute_lensing_U_map(imap) for imap in input_maps], order='C')        
            
        elif filtering=='V':
            return np.asarray([self._compute_lensing_V_map(imap) for imap in input_maps], order='C')        
        
        elif filtering=='V-ISW':
            return np.asarray([self._compute_isw_V_map(imap) for imap in input_maps], order='C')        
        
        elif 'neural-alpha' in filtering:
            n = int(filtering.split('-')[2])
            return np.asarray([[self._compute_weighted_map_single(imap, self.alpha_lXs[n][i], radial_index) for imap in input_maps] for i in range(self.neural_terms[n])], order='C')
        
        elif 'neural-beta' in filtering:
            n = int(filtering.split('-')[2])
            return np.asarray([[self._compute_weighted_map_single(imap, self.beta_lXs[n][i], radial_index) for imap in input_maps] for i in range(self.neural_terms[n])], order='C')

        elif 'neural-gamma' in filtering:
            n = int(filtering.split('-')[2])
            return np.asarray([[self._compute_weighted_map_single(imap, self.gamma_lXs[n][i], radial_index) for imap in input_maps] for i in range(self.neural_terms[n])], order='C')

        else:
            raise Exception("Filtering %s is not implemented!"%filtering)
    
    def _apply_all_filters(self, input_map):
        """Compute the processed fields with all relevant filterings for a single input map."""
        
        # Output array
        output = {}
        
        # Compute local maps
        if 'f_m1' in self.to_compute:
            output['f_m1'] = self._compute_weighted_maps(input_map, self.flXs_m1)
              
        if 'f_p2' in self.to_compute:
            output['f_p2'] = self._compute_weighted_maps(input_map, self.flXs_p2)
        
        # Compute equilateral maps
        if 'f_p1' in self.to_compute:
            output['f_p1'] = self._compute_weighted_maps(input_map, self.flXs_p1)
            
        if 'f_p0' in self.to_compute:
            output['f_p0'] = self._compute_weighted_maps(input_map, self.flXs_p0) 

        # Compute other maps
        if 'f_m2' in self.to_compute:
            output['f_m2'] = self._compute_weighted_maps(input_map, self.flXs_m2)

        if 'f_p3' in self.to_compute:
            output['f_p3'] = self._compute_weighted_maps(input_map, self.flXs_p3)

        if 'f_p4' in self.to_compute:
            output['f_p4'] = self._compute_weighted_maps(input_map, self.flXs_p4)

        # Compute binned maps (in radial chunks later if bin_r_chunk is set)
        if 'f_bin' in self.to_compute and getattr(self, 'bin_r_chunk', 0):
            output['h_lm'] = input_map
        elif 'f_bin' in self.to_compute:
            # Flatten all bins to one dimension
            flXs_flat = self.flXs_bin.transpose(0, 1, 3, 2).reshape(self.flXs_bin.shape[0], self.flXs_bin.shape[1], -1)
            # Assemble output and reshape
            output['f_bin'] = self._compute_weighted_maps(input_map, flXs_flat).reshape(self.nbin1d, self.N_r, self.base.Npix)
             
        # Compute lensing maps
        if 'u' in self.to_compute:
            output['u'] = self._compute_lensing_U_map(input_map)        
            
        if 'v' in self.to_compute:
            output['v'] = self._compute_lensing_V_map(input_map)
            
        if 'v-isw' in self.to_compute:
            output['v-isw'] = self._compute_isw_V_map(input_map)
            
        if self.neural_inputs is not None:
            for n in self.neural_inds:
                output['neural-alpha-%d'%n] = np.zeros((self.neural_terms[n], len(self.alpha_lXs[n][0,0,0]),self.base.Npix),order='C',dtype=np.float64)
                output['neural-beta-%d'%n] = np.zeros((self.neural_terms[n], len(self.beta_lXs[n][0,0,0]),self.base.Npix),order='C',dtype=np.float64)
                if not self.neural_cyclic[n]:
                    output['neural-gamma-%d'%n] = np.zeros((self.neural_terms[n],len(self.gamma_lXs[n][0,0,0]),self.base.Npix),order='C',dtype=np.float64)
                for i in range(self.neural_terms[n]):
                    output['neural-alpha-%d'%n][i] = self._compute_weighted_maps(input_map, self.alpha_lXs[n][i])
                    output['neural-beta-%d'%n][i] = self._compute_weighted_maps(input_map, self.beta_lXs[n][i])
                    if not self.neural_cyclic[n]:
                        output['neural-gamma-%d'%n][i] = self._compute_weighted_maps(input_map, self.gamma_lXs[n][i])
            
        return output
    
    ### SIMULATION FUNCTIONS
    def _process_sim(self, sim, input_type='map'):
        """
        Process a single input simulation. This is used for the linear term of the bispectrum estimator.
        
        We return a set of weighted maps for this simulation (filtered by e.g. p_l^X).
        """
        # Transform to Fourier space and normalize appropriately
        if input_type=='Sinv_map':
            assert sim.shape[1]==self.lminfilt.sum(), "S^-1.sim has the wrong shape!"
            h_sim_lm = sim.copy()
        else:
            t_init = time.time()
            h_sim_lm = np.asarray(self.applySinv(sim, input_type=input_type, lmax=self.lmax)[:,self.lminfilt],order='C')
            self.timers['Sinv'] += time.time()-t_init
        
        # Compute processed maps
        proc_maps = self._apply_all_filters(h_sim_lm)
        return proc_maps

    def load_sims(self, load_sim, N_sims, verb=False, preload=True, input_type='map'):
        """
        Load in and preprocess N_sim Monte Carlo simulations used in the linear term of the bispectrum estimator.

        The input is a function which loads the simulation in map- or harmonic-space given an index (0 to N_sims-1).

        If preload=False, the simulation products will not be stored in memory, but instead accessed when necessary. This greatly reduces memory usage, but is less CPU efficient if many datasets are analyzed together.
        
        These can alternatively be generated with a fiducial spectrum using the generate_sims script.
        """
        
        self.N_it = N_sims
        print("Using %d Monte Carlo simulations"%self.N_it)

        if preload:
            self.preload = True

            # Check we have initialized correctly
            if self.ints_1d and (not hasattr(self,'r_arr')):
                raise Exception("Need to supply radial integration points or run optimize_radial_sampling_1d()!")
            
            #  Define list of maps
            self.proc_maps = []

            # Iterate over simulations and preprocess appropriately    
            for ii in range(self.N_it):
                if ii%5==0 and verb: print("Processing bias simulation %d of %d"%(ii+1,self.N_it))

                # Load and process simulation
                self.proc_maps.append(self._process_sim(load_sim(ii), input_type=input_type))
        else:
            self.preload = False
            if verb: print("No preloading; simulations will be loaded and accessed at runtime.")
            
            # Simply save iterator and continue (simulations will be processed in serial later) 
            self.load_sim_data = lambda ii: self._process_sim(load_sim(ii), input_type=input_type)
            
    def generate_sims(self, N_sims, Cl_input=[], preload=True, verb=False):
        """
        Generate Monte Carlo simulations used in the linear term of the bispectrum generator. 
        These are pure GRFs. By default, they are generated with the input survey mask.
        
        If preload=True, we create N_sims simulations and store the relevant transformations into memory.
        If preload=False, we store only the function used to generate the sims, which will be processed later. This is cheaper on memory, but less CPU efficient if many datasets are analyzed together.
        
        We can alternatively load custom simulations using the load_sims script.
        """

        self.N_it = N_sims
        print("Using %d Monte Carlo simulations"%self.N_it)
        
        # Define input power spectrum (with noise)
        if len(Cl_input)==0:
            Cl_input = self.base.Cl_tot

        if preload:
            self.preload = True

            # Check we have initialized correctly
            if self.ints_1d and (not hasattr(self,'r_arr')):
                raise Exception("Need to supply radial integration points or run optimize_radial_sampling_1d()!")
            
            # Define lists of maps
            self.proc_maps = []
            
            # Iterate over simulations
            for ii in range(self.N_it):
                if ii%5==0 and verb: print("Generating bias simulation %d of %d"%(ii+1,self.N_it))
                
                # Generate simulation and compute P, Q maps
                if self.ones_mask:
                    sim_lm = self.base.generate_data(int(1e5)+ii, Cl_input=Cl_input, output_type='harmonic', lmax=self.lmax, deconvolve_beam=False)
                    self.proc_maps.append(self._process_sim(sim_lm, input_type='harmonic'))
                else:
                    sim = self.mask*self.base.generate_data(int(1e5)+ii, Cl_input=Cl_input, deconvolve_beam=False)
                    self.proc_maps.append(self._process_sim(sim))

        else:
            self.preload = False
            if verb: print("No preloading; simulations will be loaded and accessed at runtime.")
            
            # Simply save iterator and continue (simulations will be processed in serial later) 
            if self.ones_mask:
                self.load_sim_data = lambda ii: self._process_sim(self.base.generate_data(int(1e5)+ii, Cl_input=Cl_input, output_type='harmonic', lmax=self.lmax, deconvolve_beam=False), input_type='harmonic')
            else:
                self.load_sim_data = lambda ii: self._process_sim(self.mask*self.base.generate_data(int(1e5)+ii, Cl_input=Cl_input, deconvolve_beam=False))
    
    ### FISHER MATRIX FUNCTIONS
    @_timer_func('fish_outer')
    def _assemble_fish(self, Q3_a, Q3_b, sym=False):
        """Compute Fisher matrix between two Q arrays as an outer product. This is parallelized across the l,m axis."""
        return outer_product_bspec(Q3_a, Q3_b, self.base.nthreads, sym)

    def _weight_Q_maps(self, tmp_Q, weighting='Ainv'):
        """Apply inplace weighting to a Q map to form output array. This includes factors of S^-1.P if necessary."""
        
        for index in range(self.total_size):
            if weighting=='Ainv':
                # Construct l-space map down to l=0
                full_Q = np.zeros((1+2*self.pol,len(self.lminfilt)),dtype=np.complex128)
                full_Q[:,self.lminfilt] = self.beam_lm*tmp_Q[index]
                # Compute S^-1.P.Q
                t_init = time.time()
                if self.ones_mask:
                    tmp_Q[index] = self.applySinv(full_Q,input_type='harmonic', lmax=self.lmax)[:,self.lminfilt]
                else:
                    tmp_Q[index] = self.applySinv(self.mask*self.base.to_map(full_Q,lmax=self.lmax), lmax=self.lmax)[:,self.lminfilt]
                self.timers['Sinv'] += time.time()-t_init
            elif weighting=='Sinv':
                tmp_Q[index] = self.m_weight*tmp_Q[index]   

    @_timer_func('fish_deriv')
    def _transform_maps(self, map12, flXs, weights, spin=0, lm_map=None):
        """Compute Sum_i w_i M_LM f^X_L(i) for real-space map M(n). We optionally average over spins."""
        if spin==0:
            if lm_map is None:
                lm_map = np.asarray(self.base.to_lm_vec(map12,lmax=self.lmax)[:,self.lminfilt],order='C')
            return self.utils.radial_sum(lm_map, weights, flXs)
        elif spin==1:
            if lm_map is None:
                lm_map = np.asarray(self.base.to_lm_vec([map12,map12.conjugate()],spin=1,lmax=self.lmax)[:,:,self.lminfilt],order='C')
            return self.utils.radial_sum_spin1(lm_map, weights, flXs)
        else:
            raise Exception(f"Wrong spin s = {spin}!")

    def _compute_fisher_derivatives(self, templates, verb=False, input_derivatives={}, weights=None):
        """Compute the derivative of the ideal Fisher matrix with respect to the weights for each template of interest.

        By default, the radial points carry the quadrature weights; a dictionary of per-template weights can be supplied instead."""

        # Output array
        output = {}
        
        # Compute arrays
        # NB: using exact Gauss-Legendre integration in mu
        [mus, w_mus] = p_roots(2*self.lmax+1)
        ls = np.arange(self.lmin,self.lmax+1)
        legs = np.asarray([legendre_p_all(self.lmax,mus[i])[0][self.lmin:] for i in range(len(mus))])
            
        t_init = time.time()
        for template in templates:

            # Load from input dictionary if possible
            if template in input_derivatives.keys():
                if verb: print("\tLoading derivative %s from input dictionary!"%template)
                output[template] = input_derivatives[template]
                continue

            # Define the weights of the radial points
            if weights is not None:
                w = weights[template]
            else:
                w = self.quad_weights_1d

            # Compute derivative matrices from scratch
            if template=='fNL-loc':
                if verb: print("\tComputing fNL-loc Fisher matrix derivative exactly")
                deriv_matrix = np.asarray(fisher_deriv_fNL_loc(self.flXs_m1, self.flXs_p2, w, np.asarray(self.base.beam[:,None]*self.base.beam[None,:]*self.base.inv_Cl_tot_mat,order='C'),
                                    legs, w_mus, self.lmin, self.lmax, self.base.nthreads))

            elif template=='fNL-eq':
                if verb: print("\tComputing fNL-eq Fisher matrix derivative exactly")
                deriv_matrix = np.asarray(fisher_deriv_fNL_eq(self.flXs_m1, self.flXs_p2, self.flXs_p1, self.flXs_p0, w, np.asarray(self.base.beam[:,None]*self.base.beam[None,:]*self.base.inv_Cl_tot_mat,order='C'),
                                    legs, w_mus, self.lmin, self.lmax, self.base.nthreads))

            elif template=='fNL-orth':
                if verb: print("\tComputing fNL-orth Fisher matrix derivative exactly")
                deriv_matrix = np.asarray(fisher_deriv_fNL_orth(self.flXs_m1, self.flXs_p2, self.flXs_p1, self.flXs_p0, w, np.asarray(self.base.beam[:,None]*self.base.beam[None,:]*self.base.inv_Cl_tot_mat,order='C'),
                                    legs, w_mus, self.lmin, self.lmax, self.base.nthreads))

            elif template=='fNL-orth2':
                if verb: print("\tComputing fNL-orth2 Fisher matrix derivative exactly")
                deriv_matrix = np.asarray(fisher_deriv_fNL_orth2(np.asarray([self.flXs_m2, self.flXs_m1, self.flXs_p0, self.flXs_p1, self.flXs_p2, self.flXs_p3, self.flXs_p4], order='C',dtype=np.float64), w, np.asarray(self.base.beam[:,None]*self.base.beam[None,:]*self.base.inv_Cl_tot_mat,order='C'),
                                    legs, w_mus, self.lmin, self.lmax, self.base.nthreads))

            elif template=='binned':
                if verb: print("\tComputing binned Fisher matrix derivative exactly")
                flXs_bin_sum = np.asarray(self.flXs_bin.sum(axis=3), order='C', dtype=np.float64)
                deriv_matrix = np.asarray(fisher_deriv_fNL_binned(flXs_bin_sum, w, np.asarray(self.base.beam[:,None]*self.base.beam[None,:]*self.base.inv_Cl_tot_mat,order='C'),
                                    legs, w_mus, self.lmin, self.lmax, self.base.nthreads))

            elif 'neural' in template:
                n = int(template.split('-')[1])
                if verb: print("\tComputing neural-%d Fisher matrix derivative exactly"%n)
                if not self.neural_cyclic[n]:
                    deriv_matrix = np.asarray(fisher_deriv_neural(self.alpha_lXs[n], self.beta_lXs[n], self.gamma_lXs[n], self.neural_weights[n], w, np.asarray(self.base.beam[:,None]*self.base.beam[None,:]*self.base.inv_Cl_tot_mat,order='C'),
                                        legs, w_mus, self.lmin, self.lmax, self.base.nthreads))
                else:
                    deriv_matrix = np.asarray(fisher_deriv_neural_cyclic(self.alpha_lXs[n], self.beta_lXs[n], self.neural_weights[n], w, np.asarray(self.base.beam[:,None]*self.base.beam[None,:]*self.base.inv_Cl_tot_mat,order='C'),
                                        legs, w_mus, self.lmin, self.lmax, self.base.nthreads))
                
            else:
                raise Exception("Template %s not implemented!"%template)
                
            output[template] = np.sum(deriv_matrix), deriv_matrix
            
        self.timers['analytic_fisher'] += time.time()-t_init

        return output
    
    ### NUMERATOR
    @_timer_func('numerator')
    def Bl_numerator(self, data, include_linear_term=True, verb=False, input_type='map', return_cubic=False):
        """
        Compute the numerator of the quasi-optimal bispectrum estimator for all templates.

        We optionally include the linear terms, which can reduce the estimator variance.
        """
        # Check we have initialized correctly
        if self.ints_1d and (not hasattr(self,'r_arr')):
            raise Exception("Need to supply radial integration points or run optimize_radial_sampling_1d()!")
        
        # Check if simulations have been supplied
        if not hasattr(self, 'preload') and include_linear_term:
            raise Exception("Need to generate or specify bias simulations!")

        # Check input data format
        if self.pol:
            assert len(data)==3, "Data must contain T, Q, U components!"
        else:
            if input_type=='map':
                assert (len(data)==1 and len(data[0])==self.base.Npix) or len(data)==self.base.Npix, "Data must contain T only!"

        # Apply S^-1 to data and transform to harmonic space
        if input_type == 'Sinv_map':
            assert data.shape[1]==self.lminfilt.sum(), "S^-1.data has the wrong shape!"
            h_data_lm = data.copy()
        else:
            t_init = time.time()
            h_data_lm = np.asarray(self.applySinv(data, input_type=input_type, lmax=self.lmax)[:,self.lminfilt], order='C')
            self.timers['Sinv'] += time.time()-t_init
           
        # Compute all relevant weighted maps
        proc_maps = self._apply_all_filters(h_data_lm)
        
        # Define 3- and 1-field arrays
        b3_num = np.zeros(self.total_size)
        if include_linear_term:
            b1_num = np.zeros(self.total_size)
            
        if verb: print("# Assembling bispectrum numerator (3-field term)")
        index = 0
        for t in self.templates:
            
            if t=='fNL-loc':
                # fNL-local template
                print("Computing fNL-local template")
                
                t_init = time.time()
                b3_num[index] = 3./5.*self.utils.fnl_sum(self.r_weights[t], proc_maps['f_m1'], proc_maps['f_m1'], proc_maps['f_p2'])*self.base.A_pix
                index += 1
                self.timers['fNL_summation'] += time.time()-t_init
                
            elif t=='fNL-eq':
                # fNL-eq template
                print("Computing fNL-eq template")
                
                t_init = time.time()
                summ  = 6*self.utils.fnl_sum(self.r_weights[t], proc_maps['f_p1'], proc_maps['f_p0'], proc_maps['f_m1'])
                summ -= 3*self.utils.fnl_sum(self.r_weights[t], proc_maps['f_m1'], proc_maps['f_m1'], proc_maps['f_p2'])
                summ -= 2*self.utils.fnl_sum(self.r_weights[t], proc_maps['f_p0'], proc_maps['f_p0'], proc_maps['f_p0'])
                b3_num[index] = 3./5.*summ*self.base.A_pix
                index += 1
                self.timers['fNL_summation'] += time.time()-t_init

            elif t=='fNL-orth':
                # fNL-eq template
                print("Computing fNL-orth template")
                
                t_init = time.time()
                summ  = 18*self.utils.fnl_sum(self.r_weights[t], proc_maps['f_p1'], proc_maps['f_p0'], proc_maps['f_m1'])
                summ -= 9*self.utils.fnl_sum(self.r_weights[t], proc_maps['f_m1'], proc_maps['f_m1'], proc_maps['f_p2'])
                summ -= 8*self.utils.fnl_sum(self.r_weights[t], proc_maps['f_p0'], proc_maps['f_p0'], proc_maps['f_p0'])
                b3_num[index] = 3./5.*summ*self.base.A_pix
                index += 1
                self.timers['fNL_summation'] += time.time()-t_init

            elif t=='fNL-orth2':
                # fNL-eq template
                print("Computing fNL-orth2 template")

                t_init = time.time()
                p = 27./(743./(7.*(20*np.pi**2.-193.))-21.)
                summ = -(2+20./9.*p)*self.utils.fnl_sum(self.r_weights[t], proc_maps['f_p0'], proc_maps['f_p0'], proc_maps['f_p0'])
                summ += (6+10./3.*p)*self.utils.fnl_sum(self.r_weights[t], proc_maps['f_m1'], proc_maps['f_p0'], proc_maps['f_p1'])
                summ -= 20./9.*p*self.utils.fnl_sum(self.r_weights[t], proc_maps['f_m2'], proc_maps['f_p1'], proc_maps['f_p1'])
                summ -= (3+p)*self.utils.fnl_sum(self.r_weights[t], proc_maps['f_m1'], proc_maps['f_m1'], proc_maps['f_p2'])
                summ += 10./3.*p*self.utils.fnl_sum(self.r_weights[t], proc_maps['f_m2'], proc_maps['f_p0'], proc_maps['f_p2'])
                summ -= 4./3.*p*self.utils.fnl_sum(self.r_weights[t], proc_maps['f_m2'], proc_maps['f_m1'], proc_maps['f_p3'])
                summ += 1./9.*p*self.utils.fnl_sum(self.r_weights[t], proc_maps['f_m2'], proc_maps['f_m2'], proc_maps['f_p4'])
                b3_num[index] = 3./5.*summ*self.base.A_pix
                index += 1
                self.timers['fNL_summation'] += time.time()-t_init

            elif 'neural' in t:
                # Neural-network input template
                n = int(t.split('-')[1])
                print("Computing neural-%d template"%n)
                
                t_init = time.time()
                if not self.neural_cyclic[n]:
                    b3_num[index] = 3./5.*self.utils.neural_sum(self.r_weights[t], self.neural_weights[n], proc_maps['neural-alpha-%d'%n], proc_maps['neural-beta-%d'%n], proc_maps['neural-gamma-%d'%n])*self.base.A_pix 
                else: 
                    b3_num[index] = 3./5.*self.utils.neural_sum(self.r_weights[t], self.neural_weights[n], proc_maps['neural-alpha-%d'%n], proc_maps['neural-beta-%d'%n], proc_maps['neural-beta-%d'%n])*self.base.A_pix
                index += 1
                self.timers['fNL_summation'] += time.time()-t_init
                
            elif t=='isw-lensing':
                # ISW-Lensing template
                print("Computing ISW-lensing template")
                
                t_init = time.time()
                b3_num[index] = 0.5*isw_bispectrum_sum(proc_maps['u'], proc_maps['v'], proc_maps['v-isw'], self.base.nthreads)*self.base.A_pix
                index += 1
                self.timers['lensing_summation'] += time.time()-t_init

            elif t=='binned':
                
                # Binned bispectra
                print("Computing binned template")
                t_init = time.time()
                if getattr(self, 'bin_r_chunk', 0):
                    for r0 in range(0, self.N_r, self.bin_r_chunk):
                        r_slice = slice(r0, min(r0+self.bin_r_chunk, self.N_r))
                        t_maps = time.time()
                        bin_maps = self._compute_bin_maps(h_data_lm, r_slice)
                        t_init += time.time()-t_maps
                        self.utils.assemble_b3_binned_tiled(np.searchsorted(self.unique_bin_ids, self.k_triplet_ids[:,3]).astype(np.int32), self.k_triplet_ids.astype(np.int32), self.bin_degeneracy.astype(np.int32), b3_num, index, self.base.A_pix, np.ascontiguousarray(self.r_weights[t][r_slice]), bin_maps, 1024)
                else:
                    self.utils.assemble_b3_binned(self.unique_bin_ids.astype(np.int32), self.k_triplet_ids.astype(np.int32), self.bin_degeneracy.astype(np.int32), b3_num, index, self.base.A_pix, self.r_weights[t], proc_maps['f_bin'])
                index += len(self.unique_bin_ids)
                self.timers['fNL_summation'] += time.time()-t_init

        if include_linear_term:

            # Iterate over simulations
            bin_h_lms = []
            for isim in range(self.N_it):
                if verb: print("# Assembling bispectrum linear term for simulation %d of %d"%(isim+1,self.N_it))

                # Load processed bias simulations
                if self.preload:
                    this_proc_maps = self.proc_maps[isim]
                else:
                    this_proc_maps = self.load_sim_data(isim)

                # Compute templates
                index = 0
                for t in self.templates:
                    if t=='fNL-loc':
                        t_init = time.time()
                        
                        # Sum over permutations
                        summ  = 2.*self.utils.fnl_sum(self.r_weights[t], proc_maps['f_m1'], this_proc_maps['f_m1'], this_proc_maps['f_p2'])
                        summ += self.utils.fnl_sum(self.r_weights[t], this_proc_maps['f_m1'], this_proc_maps['f_m1'], proc_maps['f_p2'])
                        b1_num[index] += -3./5.*summ*self.base.A_pix/self.N_it
                        index += 1
                        self.timers['fNL_summation'] += time.time()-t_init
                        
                    elif t=='fNL-eq':
                        t_init = time.time()

                        # Sum over permutations
                        summ  = 6*self.utils.fnl_sum(self.r_weights[t], proc_maps['f_p1'], this_proc_maps['f_p0'], this_proc_maps['f_m1'])
                        summ += 6*self.utils.fnl_sum(self.r_weights[t], this_proc_maps['f_p1'], proc_maps['f_p0'], this_proc_maps['f_m1'])
                        summ += 6*self.utils.fnl_sum(self.r_weights[t], this_proc_maps['f_p1'], this_proc_maps['f_p0'], proc_maps['f_m1'])
                        summ -= 6*self.utils.fnl_sum(self.r_weights[t], proc_maps['f_m1'], this_proc_maps['f_m1'], this_proc_maps['f_p2'])
                        summ -= 3*self.utils.fnl_sum(self.r_weights[t], this_proc_maps['f_m1'], this_proc_maps['f_m1'], proc_maps['f_p2'])
                        summ -= 6*self.utils.fnl_sum(self.r_weights[t], proc_maps['f_p0'], this_proc_maps['f_p0'], this_proc_maps['f_p0'])
                        b1_num[index] += -3./5.*summ*self.base.A_pix/self.N_it
                        index += 1
                        self.timers['fNL_summation'] += time.time()-t_init

                    elif t=='fNL-orth':
                        t_init = time.time()
                        
                        # Sum over permutations
                        summ  = 18*self.utils.fnl_sum(self.r_weights[t], proc_maps['f_p1'], this_proc_maps['f_p0'], this_proc_maps['f_m1'])
                        summ += 18*self.utils.fnl_sum(self.r_weights[t], this_proc_maps['f_p1'], proc_maps['f_p0'], this_proc_maps['f_m1'])
                        summ += 18*self.utils.fnl_sum(self.r_weights[t], this_proc_maps['f_p1'], this_proc_maps['f_p0'], proc_maps['f_m1'])
                        summ -= 18*self.utils.fnl_sum(self.r_weights[t], proc_maps['f_m1'], this_proc_maps['f_m1'], this_proc_maps['f_p2'])
                        summ -= 9*self.utils.fnl_sum(self.r_weights[t], this_proc_maps['f_m1'], this_proc_maps['f_m1'], proc_maps['f_p2'])
                        summ -= 24*self.utils.fnl_sum(self.r_weights[t], proc_maps['f_p0'], this_proc_maps['f_p0'], this_proc_maps['f_p0'])
                        b1_num[index] += -3./5.*summ*self.base.A_pix/self.N_it
                        index += 1
                        self.timers['fNL_summation'] += time.time()-t_init

                    elif t=='fNL-orth2':
                        t_init = time.time()

                        # Sum over permutations
                        summ  = 6*self.utils.fnl_sum(self.r_weights[t], proc_maps['f_p1'], this_proc_maps['f_p0'], this_proc_maps['f_m1'])
                        summ += 6*self.utils.fnl_sum(self.r_weights[t], this_proc_maps['f_p1'], proc_maps['f_p0'], this_proc_maps['f_m1'])
                        summ += 6*self.utils.fnl_sum(self.r_weights[t], this_proc_maps['f_p1'], this_proc_maps['f_p0'], proc_maps['f_m1'])
                        summ -= 6*self.utils.fnl_sum(self.r_weights[t], proc_maps['f_m1'], this_proc_maps['f_m1'], this_proc_maps['f_p2'])
                        summ -= 3*self.utils.fnl_sum(self.r_weights[t], this_proc_maps['f_m1'], this_proc_maps['f_m1'], proc_maps['f_p2'])
                        summ -= 6*self.utils.fnl_sum(self.r_weights[t], proc_maps['f_p0'], this_proc_maps['f_p0'], this_proc_maps['f_p0'])
                        
                        # Sum over permutations
                        p = 27./(743./(7.*(20*np.pi**2.-193.))-21.)
                        summ  = -3.*(2+20./9.*p)*self.utils.fnl_sum(self.r_weights[t], proc_maps['f_p0'], this_proc_maps['f_p0'], this_proc_maps['f_p0'])
                        
                        summ += (6+10./3.*p)*self.utils.fnl_sum(self.r_weights[t], proc_maps['f_m1'], this_proc_maps['f_p0'], this_proc_maps['f_p1'])
                        summ += (6+10./3.*p)*self.utils.fnl_sum(self.r_weights[t], this_proc_maps['f_m1'], proc_maps['f_p0'], this_proc_maps['f_p1'])
                        summ += (6+10./3.*p)*self.utils.fnl_sum(self.r_weights[t], this_proc_maps['f_m1'], this_proc_maps['f_p0'], proc_maps['f_p1'])
                        
                        summ -= 20./9.*p*self.utils.fnl_sum(self.r_weights[t], proc_maps['f_m2'], this_proc_maps['f_p1'], this_proc_maps['f_p1'])
                        summ -= 40./9.*p*self.utils.fnl_sum(self.r_weights[t], this_proc_maps['f_m2'], proc_maps['f_p1'], this_proc_maps['f_p1'])
                        
                        summ -= 2*(3+p)*self.utils.fnl_sum(self.r_weights[t], proc_maps['f_m1'], this_proc_maps['f_m1'], this_proc_maps['f_p2'])
                        summ -= (3+p)*self.utils.fnl_sum(self.r_weights[t], this_proc_maps['f_m1'], this_proc_maps['f_m1'], proc_maps['f_p2'])
                        
                        summ += 10./3.*p*self.utils.fnl_sum(self.r_weights[t], proc_maps['f_m2'], this_proc_maps['f_p0'], this_proc_maps['f_p2'])
                        summ += 10./3.*p*self.utils.fnl_sum(self.r_weights[t], this_proc_maps['f_m2'], proc_maps['f_p0'], this_proc_maps['f_p2'])
                        summ += 10./3.*p*self.utils.fnl_sum(self.r_weights[t], this_proc_maps['f_m2'], this_proc_maps['f_p0'], proc_maps['f_p2'])
                        
                        summ -= 4./3.*p*self.utils.fnl_sum(self.r_weights[t], proc_maps['f_m2'], this_proc_maps['f_m1'], this_proc_maps['f_p3'])
                        summ -= 4./3.*p*self.utils.fnl_sum(self.r_weights[t], this_proc_maps['f_m2'], proc_maps['f_m1'], this_proc_maps['f_p3'])
                        summ -= 4./3.*p*self.utils.fnl_sum(self.r_weights[t], this_proc_maps['f_m2'], this_proc_maps['f_m1'], proc_maps['f_p3'])
                        
                        summ += 2./9.*p*self.utils.fnl_sum(self.r_weights[t], proc_maps['f_m2'], this_proc_maps['f_m2'], this_proc_maps['f_p4'])
                        summ += 1./9.*p*self.utils.fnl_sum(self.r_weights[t], this_proc_maps['f_m2'], this_proc_maps['f_m2'], proc_maps['f_p4'])


                        b1_num[index] += -3./5.*summ*self.base.A_pix/self.N_it
                        index += 1
                        self.timers['fNL_summation'] += time.time()-t_init
                        
                    elif 'neural' in t:
                        n = int(t.split('-')[1])
                        t_init = time.time()
                        
                        # Sum over permutations
                        if not self.neural_cyclic[n]:
                            summ  = self.utils.neural_sum(self.r_weights[t], self.neural_weights[n], this_proc_maps['neural-alpha-%d'%n], this_proc_maps['neural-beta-%d'%n], proc_maps['neural-gamma-%d'%n])
                            summ += self.utils.neural_sum(self.r_weights[t], self.neural_weights[n], this_proc_maps['neural-alpha-%d'%n], this_proc_maps['neural-gamma-%d'%n], proc_maps['neural-beta-%d'%n])
                            summ += self.utils.neural_sum(self.r_weights[t], self.neural_weights[n], this_proc_maps['neural-beta-%d'%n], this_proc_maps['neural-gamma-%d'%n], proc_maps['neural-alpha-%d'%n])
                            b1_num[index] += -3./5.*summ*self.base.A_pix/self.N_it
                        else:
                            summ  = 2.*self.utils.neural_sum(self.r_weights[t], self.neural_weights[n], this_proc_maps['neural-alpha-%d'%n], this_proc_maps['neural-beta-%d'%n], proc_maps['neural-beta-%d'%n])
                            summ += self.utils.neural_sum(self.r_weights[t], self.neural_weights[n], this_proc_maps['neural-beta-%d'%n], this_proc_maps['neural-beta-%d'%n], proc_maps['neural-alpha-%d'%n])
                            b1_num[index] += -3./5.*summ*self.base.A_pix/self.N_it
                        index += 1
                        self.timers['fNL_summation'] += time.time()-t_init
                    
                    elif t=='isw-lensing':
                        t_init = time.time()

                        # Sum over 3 permutations
                        summ =  isw_bispectrum_sum(proc_maps['u'], this_proc_maps['v'], this_proc_maps['v-isw'], self.base.nthreads)
                        summ += isw_bispectrum_sum(this_proc_maps['u'], proc_maps['v'], this_proc_maps['v-isw'], self.base.nthreads)
                        summ += isw_bispectrum_sum(this_proc_maps['u'], this_proc_maps['v'], proc_maps['v-isw'], self.base.nthreads)
                        b1_num[index] += -0.5*summ*self.base.A_pix/self.N_it
                        index += 1
                        self.timers['lensing_summation'] += time.time()-t_init

                    elif t=='binned':

                        t_init = time.time()
                        if getattr(self, 'bin_r_chunk', 0):
                            bin_index = index
                            bin_h_lms.append(this_proc_maps['h_lm'])
                        else:
                            self.utils.assemble_b1_binned(self.unique_bin_ids.astype(np.int32), self.k_triplet_ids.astype(np.int32), self.bin_degeneracy.astype(np.int32), b1_num, index, self.base.A_pix, self.N_it, self.r_weights[t], proc_maps['f_bin'], this_proc_maps['f_bin'])
                        index += len(self.unique_bin_ids)
                        self.timers['fNL_summation'] += time.time()-t_init

            # Binned linear term in radial chunks
            if len(bin_h_lms) > 0:
                t_init = time.time()
                for r0 in range(0, self.N_r, self.bin_r_chunk):
                    r_slice = slice(r0, min(r0+self.bin_r_chunk, self.N_r))
                    t_maps = time.time()
                    data_bin_maps = self._compute_bin_maps(h_data_lm, r_slice)
                    t_init += time.time()-t_maps
                    for isim in range(self.N_it):
                        t_maps = time.time()
                        sim_bin_maps = self._compute_bin_maps(bin_h_lms[isim], r_slice)
                        t_init += time.time()-t_maps
                        self.utils.assemble_b1_binned_tiled(np.searchsorted(self.unique_bin_ids, self.k_triplet_ids[:,3]).astype(np.int32), self.k_triplet_ids.astype(np.int32), self.bin_degeneracy.astype(np.int32), b1_num, bin_index, self.base.A_pix, self.N_it, np.ascontiguousarray(self.r_weights['binned'][r_slice]), data_bin_maps, sim_bin_maps, 1024)
                self.timers['fNL_summation'] += time.time()-t_init
                
        if include_linear_term:
            b_num = b3_num+b1_num
        else:
            b_num = b3_num

        if return_cubic:
            return b_num, b3_num
        else:
            return b_num

    @_timer_func('numerator')
    def Bl_numerator_batch(self, data_lms, sim_lms, n_ring_chunks=4, group_size=10, pix_block=64, checkpoint=None, verb=False):
        """
        Compute the numerators (cubic plus linear terms) for a batch of S^-1-filtered datasets, with the linear term estimated from a set of S^-1-filtered bias simulations.

        For each dataset this is equivalent to Bl_numerator(data, include_linear_term=True, input_type='Sinv_map') with the bias simulations sim_lms, for the fNL-loc, fNL-eq, fNL-orth, isw-lensing and binned templates.
        The products of bias-simulation maps are summed in pixel space before contracting with each dataset, so the cost scales as len(data_lms)+len(sim_lms), rather than their product.
        Maps are synthesized for one radial sampling point and one block of HEALPix rings (n_ring_chunks per map) at a time, for group_size datasets or simulations at once, and summed over cache-sized blocks of pix_block pixels.

        If checkpoint is a filename, the pixel sums are saved there after each radial sampling point, and a run is resumed from it if it exists.

        Returns the full numerators and the cubic terms, each with shape (len(data_lms), total_size).
        """
        assert self.base.backend=='ducc', "Bl_numerator_batch requires the ducc backend"
        N_data, N_sims = len(data_lms), len(sim_lms)
        for h_lm in list(data_lms)+list(sim_lms):
            assert h_lm.shape[1]==self.lminfilt.sum(), "S^-1.data has the wrong shape!"

        # Define the maps (families) and cubic terms c * Sum_r w(r) Sum_n X(n,r)Y(n,r)Z(n,r) for each template
        fam_names = [f for f in ['f_m1','f_p0','f_p1','f_p2'] if f in self.to_compute]
        fam_index = {f: i for i, f in enumerate(fam_names)}
        n_fam = len(fam_names)+('binned' in self.templates)*self.nbin1d
        term_out, term_coef, term_legs, term_temp = [], [], [], []
        index, isw_index = 0, None
        for t in self.templates:
            if t in ['fNL-loc','fNL-eq','fNL-orth']:
                if t=='fNL-loc':
                    t_terms = [(1.,('f_m1','f_m1','f_p2'))]
                elif t=='fNL-eq':
                    t_terms = [(6.,('f_p1','f_p0','f_m1')),(-3.,('f_m1','f_m1','f_p2')),(-2.,('f_p0','f_p0','f_p0'))]
                else:
                    t_terms = [(18.,('f_p1','f_p0','f_m1')),(-9.,('f_m1','f_m1','f_p2')),(-8.,('f_p0','f_p0','f_p0'))]
                for coef, legs in t_terms:
                    term_out.append(index); term_coef.append(3./5.*coef*self.base.A_pix); term_legs.append([fam_index[f] for f in legs]); term_temp.append(t)
                index += 1
            elif t=='isw-lensing':
                isw_index = index
                index += 1
            elif t=='binned':
                trip_out = np.searchsorted(self.unique_bin_ids, self.k_triplet_ids[:,3])
                for itrip in range(len(self.k_triplet_ids)):
                    term_out.append(index+trip_out[itrip]); term_coef.append(3./5.*6.*self.base.A_pix/self.bin_degeneracy[itrip])
                    term_legs.append([len(fam_names)+b for b in self.k_triplet_ids[itrip,:3]]); term_temp.append(t)
                index += len(self.unique_bin_ids)
            else:
                raise NotImplementedError("Bl_numerator_batch does not support template %s"%t)
        term_out, term_coef = np.asarray(term_out), np.asarray(term_coef)
        term_legs = np.ascontiguousarray(term_legs, dtype=np.int32)

        # Define the pairs of maps entering the linear term
        pair_index = {}
        term_pairs = np.zeros((len(term_legs),3), dtype=np.int32)
        for it, (X, Y, Z) in enumerate(term_legs):
            for j, pair in enumerate([(Y,Z),(X,Z),(X,Y)]):
                term_pairs[it,j] = pair_index.setdefault(tuple(sorted(pair)), len(pair_index))
        pairs = np.ascontiguousarray(sorted(pair_index, key=pair_index.get), dtype=np.int32)

        # Define blocks of HEALPix rings with similar numbers of pixels
        geom = self.base.ducc_geom
        ring_edges = np.unique(np.searchsorted(geom['ringstart'], np.linspace(0, self.base.Npix, n_ring_chunks+1)[:-1]).tolist()+[len(geom['theta'])])
        npix_max = max(int(geom['ringstart'][i1-1]+geom['nphi'][i1-1]-geom['ringstart'][i0]) for i0, i1 in zip(ring_edges[:-1], ring_edges[1:]))
        n_block_max = (npix_max+pix_block-1)//pix_block

        # Work arrays, allocated once and reused for each radius and block of rings
        summ_buf = np.empty((n_fam, len(self.lminfilt)), dtype=np.complex128)
        map_buf = np.empty((n_fam, 1, npix_max))
        M_buf = np.empty((n_block_max, len(pairs), pix_block))
        block_bufs = {}

        # Pixel sums of the cubic and linear terms for each dataset, term and radius
        sum3 = np.zeros((N_data, len(term_legs), self.N_r))
        sum1 = np.zeros((N_data, len(term_legs), self.N_r))
        ir_start = 0
        if checkpoint is not None and os.path.exists(checkpoint):
            ckpt = np.load(checkpoint)
            assert ckpt['sum3'].shape==sum3.shape and ckpt['N_sims']==N_sims, "Checkpoint does not match this run!"
            sum3, sum1, ir_start = ckpt['sum3'], ckpt['sum1'], int(ckpt['ir_done'])+1
            if verb: print("Resuming from radial index %d"%(ir_start+1), flush=True)
        t_start = time.time()
        for ir in range(ir_start, self.N_r):
            if verb: print("Radial index %d of %d (%.1f s)"%(ir+1, self.N_r, time.time()-t_start), flush=True)
            flX_r = [getattr(self, 'flXs_'+f[2:])[:,:,ir] for f in fam_names]
            if 'binned' in self.templates:
                flX_r += [self.flXs_bin[:,:,ir,:]]
            flX_r = np.ascontiguousarray(np.concatenate([f.reshape(f.shape[0], f.shape[1], -1) for f in flX_r], axis=2))
            for ic in range(len(ring_edges)-1):
                i0, i1 = ring_edges[ic], ring_edges[ic+1]
                npix_c = int(geom['ringstart'][i1-1]+geom['nphi'][i1-1]-geom['ringstart'][i0])
                n_block = (npix_c+pix_block-1)//pix_block

                def maps_by_block(h_lms):
                    # Maps for a group of datasets, stored by pixel block as [block, dataset, map, pixel]
                    if len(h_lms) not in block_bufs:
                        block_bufs[len(h_lms)] = np.empty((n_block_max, len(h_lms), n_fam, pix_block))
                    out = block_bufs[len(h_lms)][:n_block]
                    for i, h_lm in enumerate(h_lms):
                        self.utils.maps_to_blocks(self._compute_weighted_maps_rings(h_lm, flX_r, i0, i1, summ_buf, map_buf)[:,:npix_c], out, i)
                    return out

                # Sum products of bias-simulation maps
                M = M_buf[:n_block]
                for g0 in range(0, N_sims, group_size):
                    S = maps_by_block(sim_lms[g0:g0+group_size])
                    t_init = time.time()
                    self.utils.accumulate_pair_products(M, S, pairs, g0==0)
                    self.timers['fNL_summation'] += time.time()-t_init
                    del S

                # Contract with the dataset maps
                for g0 in range(0, N_data, group_size):
                    D = maps_by_block(data_lms[g0:g0+group_size])
                    out3 = np.zeros((D.shape[1], len(term_legs))); out1 = np.zeros((D.shape[1], len(term_legs)))
                    t_init = time.time()
                    self.utils.contract_numerator_terms(D, M, term_legs, term_pairs, out3, out1)
                    self.timers['fNL_summation'] += time.time()-t_init
                    sum3[g0:g0+D.shape[1],:,ir] += out3
                    sum1[g0:g0+D.shape[1],:,ir] += out1
                    del D
                del M
            if checkpoint is not None:
                np.savez(checkpoint+'.tmp.npz', sum3=sum3, sum1=sum1, ir_done=ir, N_sims=N_sims)
                os.replace(checkpoint+'.tmp.npz', checkpoint)

        # Assemble numerators, weighting by the radial integration weights
        b3_num = np.zeros((N_data, self.total_size))
        b1_num = np.zeros((N_data, self.total_size))
        for t in set(term_temp):
            sel = np.asarray(term_temp)==t
            for idata in range(N_data):
                np.add.at(b3_num[idata], term_out[sel], term_coef[sel]*(sum3[idata][sel]@self.r_weights[t]))
                np.add.at(b1_num[idata], term_out[sel], -term_coef[sel]/N_sims*(sum1[idata][sel]@self.r_weights[t]))

        # ISW-lensing template, summing products of bias-simulation maps in pixel space
        if isw_index is not None:
            A0, A1, B0, B1, B2, C0, C2 = [np.zeros(self.base.Npix, dtype=np.complex128) for _ in range(7)]
            for h_lm in sim_lms:
                u, v, w = self._compute_lensing_U_map(h_lm), self._compute_lensing_V_map(h_lm), self._compute_isw_V_map(h_lm)
                t_init = time.time()
                A0 += v[0].conjugate()*w
                B0 += u[0]*w
                C0 += 2.*u[0]*v[0].conjugate()
                if len(u)>1:
                    uP = u[1]+1.0j*u[2]
                    A1 += v[1].conjugate()*w-v[2].conjugate()*w.conjugate()
                    B1 += uP*w
                    B2 += uP*w.conjugate()
                    C0 += uP*v[1].conjugate()
                    C2 += uP*v[2].conjugate()
                self.timers['lensing_summation'] += time.time()-t_init
            for idata, h_lm in enumerate(data_lms):
                u, v, w = self._compute_lensing_U_map(h_lm), self._compute_lensing_V_map(h_lm), self._compute_isw_V_map(h_lm)
                t_init = time.time()
                b3_num[idata, isw_index] = 0.5*isw_bispectrum_sum(u, v, w, self.base.nthreads)*self.base.A_pix
                summ = np.sum(np.real(2.*u[0]*A0 + 2.*B0*v[0].conjugate() + C0*w))
                if len(u)>1:
                    summ += np.sum(np.real((u[1]+1.0j*u[2])*A1 + B1*v[1].conjugate() - B2*v[2].conjugate() - C2*w.conjugate()))
                b1_num[idata, isw_index] = -0.5*summ*self.base.A_pix/N_sims
                self.timers['lensing_summation'] += time.time()-t_init

        return b3_num+b1_num, b3_num

    ### OPTIMIZATION
    @_timer_func('optimization')
    def optimize_radial_sampling_1d(self, reduce_r=1, tolerance=1e-3, N_split=None, split_index=None, initial_r_points=None, initial_r_weights=None, verb=False, ideal_only=False, input_derivatives={}):
        """
        Compute the 1D radial sampling points and weights via optimization (as in Smith & Zaldarriaga 06), up to some tolerance in the Fisher distance.
        Optimization will be done for each template, analytically computing the 'distance' between template approximations
        
        Main Inputs:
            - reduce_r: Downsample the number of points in the starting radial integral grid (default: 1)
            - tolerance: Convergence threshold for the optimization (default 1e-3). This indicates the approximate error in the Fisher matrix induced by the optimization.
            
        For large problems, it is too expensive to optimize the whole matrix at once. Instead, we can split the optimization into N_split pieces, each of which is optimized separately.
        Following this, we perform a final optimization of all N_split components, using the union of all previously obtained radial points. 
        
        Additional Inputs (for chunked computations):
            - N_split (optional): Number of chunks to split the optimization into. If None, no splitting is performed.
            - split_index (optional): Index of the chunk to optimize. 
            - initial_r_points (optional): Starting set of radial points (used for the final optimization step).
            - initial_r_weights (optional): Dictionary of optimized weights for each template at the starting points (used for the final optimization step).
            - ideal_only (optional): Return the ideal Fisher matrix predictions without performing optimization.

        In the final step, the weighted sum of the chunk-optimized templates approximates the full integral, so each template is re-optimized over its own non-zero-weight points using these weights.

        Also, we can load precomputed Fisher derivatives via the input_derivatives input. These must be computed for the same reduce_r value!
        """
        assert self.ints_1d, "No 1D optimization is required for these templates!"
        t_init = time.time()

        # Check precision parameters
        assert reduce_r>0, "reduce_r parameter must be positive"
        
        if reduce_r<0.5:
            print("## Caution: very dense r-sampling requested; computation may be very slow") 
        if reduce_r>3:
            print("## Caution: very sparse r-sampling requested; computation may be inaccurate")
        
        # Create radial array
        r_raw = np.asarray(list(np.arange(1,self.r_star*0.95,50*reduce_r))+list(np.arange(self.r_star*0.95,self.r_hor*1.05,2.5*reduce_r))+list(np.arange(self.r_hor*1.05,self.r_hor+5000,50*reduce_r)))

        #r_raw = np.asarray(list(np.geomspace(1,999,1000))+list(np.arange(1000,self.r_star*0.95,50*reduce_r))+list(np.arange(self.r_star*0.95,self.r_hor*1.05,5*reduce_r))+list(np.arange(self.r_hor*1.05,self.r_hor+5000,50*reduce_r)))
        
        r_init = 0.5*(r_raw[1:]+r_raw[:-1])
        self.quad_weights_1d = r_init**2*np.diff(r_raw)
        selection = {}

        # Partition the radial indices if required or read in precomputed points
        if initial_r_points is not None:
            assert split_index is None, "Cannot specify both initial_r_points and index_split"
            assert len(initial_r_points)==len(np.unique(initial_r_points)), "initial_r_points cannot contain repeated points"
            assert initial_r_weights is not None, "Must supply the optimized weights of the initial radial points!"
            inds = np.asarray([np.where(np.abs(r_init - r) < 1e-10)[0][0] for r in initial_r_points])
            r_init = r_init[inds]
            self.quad_weights_1d = self.quad_weights_1d[inds]
        else:
            if N_split is not None:
                print("Partitioning sampling grid into %d pieces"%(N_split))                
                r_init = r_init[split_index::N_split]
                self.quad_weights_1d = self.quad_weights_1d[split_index::N_split]
        
        # Precompute k-integrals with initial r grid
        self.r_arr = r_init
        self.N_r = len(r_init)
        print("# Computing k integrals with fiducial radial grid")
        self._prepare_templates(ints_1d=True)
        
        # Reorder templates (keeping only those that require 1D optimization)
        ordered_templates = [tem for tem in self.templates if (tem in self.all_templates_1d) or ('neural' in tem)]
        
        # Create list of radial indices in the optimized representation
        inds = []

        # Compute all Fisher matrix derivatives of interest
        if verb: print("Computing all Fisher matrix derivatives")
        derivs = self._compute_fisher_derivatives(ordered_templates, verb=verb, input_derivatives=input_derivatives, weights=initial_r_weights)
        self.derivatives = derivs
        
        # Save ideal Fisher matrices
        if not hasattr(self, 'ideal_fisher'):
            self.ideal_fisher = {}
        for t in ordered_templates:
            self.ideal_fisher[t] = derivs[t][0]

        # Optionally exit and return ideal Fisher matrices
        if ideal_only:
            if verb: print("## Not performing optimization!")
            return self.ideal_fisher
            
        for template in ordered_templates:
            
            if verb: print("\nRunning optimization for template %s"%template)
            
            # Compute Fisher matrix derivative
            init_score, deriv_matrix = derivs[template][0], derivs[template][1]
            if verb: print("Initial score: %.2e"%init_score)

            # Define the weights and points available to this template (all points, unless starting from optimized weights)
            if initial_r_weights is None:
                point_weights = self.quad_weights_1d
                alive = np.arange(self.N_r)
            else:
                point_weights = initial_r_weights[template]
                alive = np.where(point_weights!=0)[0]
                deriv_matrix = deriv_matrix[alive][:,alive]
                inds = []

            def _compute_score(w_vals, full_score=False):
                """
                Compute the Fisher distance between templates given weights w_vals. This optionally computes the gradients.
                """
                if full_score:
                    return np.sum(G_mat), np.sum(np.outer(w_vals,w_vals)*deriv_matrix[inds][:,inds])
                else:
                    return np.sum(G_mat)
                
            def _test_inds(inds, score_old, w_vals):
                """Test the current set of indices"""
                score = _compute_score(w_vals)
                return score, w_vals
            
            # Check zeroth iteration
            min_diag = 1e-10*np.max(np.diag(deriv_matrix))
            G_mat, w_vals, next_inds = greedy_schur(deriv_matrix, inds, min_diag)
            if len(inds)!=0:
                # Compute score
                score, w_vals = _test_inds(inds, init_score, w_vals)
                if verb: print("Unoptimized relative score: %.2e"%(score/init_score))
            else:
                score = init_score

            # Set up iteration
            if score/init_score >= tolerance and len(next_inds)>0:

                # Define starting indices
                next_ind = next_inds[0]
                inds.append(next_ind)
                
                # Set-up memory
                w_vals_old = w_vals
                score_old = score
                    
                # Iterate until convergence
                for iit,iteration in enumerate(range(len(inds),len(alive))):
                    
                    # Define indices
                    inds[-1] = next_ind

                    # Set-up weights
                    G_mat, w_vals, next_inds = greedy_schur(deriv_matrix, inds, min_diag)
                      
                    # Compute score
                    score, w_vals = _test_inds(inds, score_old, w_vals)
                    if verb: print("Iteration %d, relative score: %.2e, old score: %.2e"%(iteration, score/init_score, score_old/init_score))

                    # Finish if converged
                    if score/init_score < tolerance:
                        break

                    # Check for errors
                    
                    # Update memory when score is accepted
                    w_vals_old = w_vals
                    score_old = score
                    
                    # Compute indices for next iteration
                    if len(next_inds)==0:
                        break
                    next_ind = next_inds[0]
                    inds.append(next_ind)

            if verb: print("\nScore threshold met with %d indices"%len(inds))
            w_opt = np.asarray(w_vals.copy())
            
            # Check final Fisher matrix
            score, fish = _compute_score(w_opt, full_score=True)
            if verb: print("Ideal %s Fisher: %.4e (initial), %.4e (optimized). Relative score: %.2e\n"%(template, init_score, fish, score/init_score))

            # Store selected points and weights
            selection[template] = alive[inds], w_opt*point_weights[alive[inds]]

        # Store attributes, taking the union of the points selected for each template
        inds = []
        for template in ordered_templates:
            inds += [i for i in selection[template][0] if i not in inds]
        self.r_arr = r_init[inds]
        self.N_r = len(self.r_arr)
        self.r_weights = {}
        for template in ordered_templates:
            # add weights, padding with zeros
            self.r_weights[template] = np.zeros(self.N_r)
            self.r_weights[template][[inds.index(i) for i in selection[template][0]]] = selection[template][1]

        # Precompute k-space integrals with new radial integration
        if verb: print("Computing k integrals with optimized radial grid")
        self._prepare_templates(ints_1d=True)

        print("\nOptimization complete after %.2f seconds"%(time.time()-t_init))
        
        return self.r_arr, self.r_weights
        
    ### NORMALIZATION
    @_timer_func('fisher')
    def compute_fisher_contribution(self, seed, verb=False):
        """
        This computes the contribution to the Fisher matrix from a single pair of GRF simulations, created internally.
        """
        # Check we have initialized correctly
        if self.ints_1d and (not hasattr(self,'r_arr')):
            raise Exception("Need to supply radial integration points or run optimize_radial_sampling_1d()!")
        
        print("Computing Fisher matrix with seed %d"%seed)
        
        # Initialize output
        fish = np.zeros((self.total_size, self.total_size),dtype='complex')

        # Compute two random realizations with known power spectrum, removing the beam
        if verb: print("# Generating GRFs")
        t_init = time.time()
        a_maps = []
        for ii in range(2):
            if self.ones_mask:
                a_maps.append(self.base.generate_data(seed=seed+int((1+ii)*1e9), output_type='harmonic',lmax=self.lmax, deconvolve_beam=True))
            else:
                # we can't truncate to l<=lmax here, since we need to apply the mask!
                a_maps.append(self.base.generate_data(seed=seed+int((1+ii)*1e9), output_type='harmonic', deconvolve_beam=True))
        self.timers['fish_grfs'] += time.time()-t_init
        
        # Define Q map code
        def compute_Q3(weighting):
            """
            Assemble and return an array of Q3 maps in real- or harmonic-space, for S^-1 or A^-1 weighting. 

            Schematically Q ~ (A[x]B[y,z]_lm + perms., and we dynamically compute each permutation of (A B)_lm.

            The outputs are either Q_i or S^-1.P.Q_i.
            """
            # Weight maps by S^-1.P or A^-1
            if verb: print("Weighting maps")
            
            t_init = time.time()
            if weighting=='Sinv':
                # Compute S^-1.P.a
                if self.ones_mask:
                    Uinv_a_lms = [np.asarray(self.applySinv(self.base.beam_lm[:,self.base.l_arr<=self.lmax]*a_lm, input_type='harmonic', lmax=self.lmax)[:,self.lminfilt],order='C') for a_lm in a_maps]
                else:
                    Uinv_a_lms = [np.asarray(self.applySinv(self.mask*self.base.to_map(self.base.beam_lm*a_lm), lmax=self.lmax)[:,self.lminfilt],order='C') for a_lm in a_maps]
                self.timers['Sinv'] += time.time()-t_init
            elif weighting=='Ainv':
                # Compute A^-1.a
                if self.ones_mask:
                    Uinv_a_lms = [np.asarray(self.base.applyAinv(a_lm, input_type='harmonic', lmax=self.lmax)[:,self.lminfilt],order='C') for a_lm in a_maps]
                else:
                    Uinv_a_lms = [np.asarray(self.base.applyAinv(a_lm, input_type='harmonic')[:,self.lfilt],order='C') for a_lm in a_maps]
                self.timers['Ainv'] += time.time()-t_init 

            
            # Define output arrays (Q11, Q22)
            Qs = np.zeros((2,self.total_size,1+2*self.pol,np.sum(self.lfilt)),dtype=np.complex128,order='C')
            # Iterate over radial indices
            for radial_index in range(self.N_r):
                if verb: print("Using radial index %d of %d"%(radial_index+1, self.N_r))
                
                # Filter maps
                if (verb and radial_index==0): print("Computing filtered maps")
                if 'f_p4' in self.to_compute:
                    if (verb and radial_index==0): print("Creating F[+4] maps")
                    Fp4_maps = self._filter_pair(Uinv_a_lms, 'F_p4', radial_index)   
                if 'f_p3' in self.to_compute:
                    if (verb and radial_index==0): print("Creating F[+3] maps")
                    Fp3_maps = self._filter_pair(Uinv_a_lms, 'F_p3', radial_index)   
                if 'f_p2' in self.to_compute:
                    if (verb and radial_index==0): print("Creating F[+2] maps")
                    Fp2_maps = self._filter_pair(Uinv_a_lms, 'F_p2', radial_index)   
                if 'f_p1' in self.to_compute:
                    if (verb and radial_index==0): print("Creating F[+1] maps")
                    Fp1_maps = self._filter_pair(Uinv_a_lms, 'F_p1', radial_index)   
                if 'f_p0' in self.to_compute:        
                    if (verb and radial_index==0): print("Creating F[0] maps")
                    Fp0_maps = self._filter_pair(Uinv_a_lms, 'F_p0', radial_index)
                    
                if 'f_m1' in self.to_compute:
                    if (verb and radial_index==0): print("Creating F[-1] maps")
                    Fm1_maps = self._filter_pair(Uinv_a_lms, 'F_m1', radial_index)   
                if 'f_m2' in self.to_compute:
                    if (verb and radial_index==0): print("Creating F[-2] maps")
                    Fm2_maps = self._filter_pair(Uinv_a_lms, 'F_m2', radial_index)   
                if 'f_bin' in self.to_compute:
                    if (verb and radial_index==0): print("Creating binned F maps")
                    F_bin_maps = self._filter_pair(Uinv_a_lms, 'F_bin', radial_index)[:,:,None,:]
                    
                if self.neural_inputs is not None:
                    if (verb and radial_index==0): print("Creating neural maps")
                    neural_alphas, neural_betas, neural_gammas = {},{},{}
                    for n in self.neural_inds:
                        neural_alphas[n] = self._filter_pair(Uinv_a_lms, 'neural-alpha-%d'%n, radial_index)
                        neural_betas[n] = self._filter_pair(Uinv_a_lms, 'neural-beta-%d'%n, radial_index)
                        if not self.neural_cyclic[n]:
                            neural_gammas[n] = self._filter_pair(Uinv_a_lms, 'neural-gamma-%d'%n, radial_index)
                
                if radial_index==0:
                    if 'u' in self.to_compute:
                        if verb: print("Creating U maps")
                        U_maps = self._filter_pair(Uinv_a_lms, 'U')
                    
                    if 'v' in self.to_compute:
                        if verb: print("Creating V maps")
                        V_maps = self._filter_pair(Uinv_a_lms, 'V')
                    
                    if 'v-isw' in self.to_compute:
                        if verb: print("Creating ISW V maps")
                        V_isw_maps = self._filter_pair(Uinv_a_lms, 'V-ISW')

                # Compute products (with symmetries)
                q_index = 0
                for t in self.templates:
                    
                    def get_map(i,index):
                        if i==-2:
                            return Fm2_maps[index]
                        elif i==-1:
                            return Fm1_maps[index]
                        elif i==0:
                            return Fp0_maps[index]
                        elif i==1:
                            return Fp1_maps[index]
                        elif i==2:
                            return Fp2_maps[index]
                        elif i==3:
                            return Fp3_maps[index]
                        elif i==4:
                            return Fp4_maps[index]
                        else:
                            raise Exception()

                    def mult(i,j,index):
                        return self.utils.multiply(get_map(i,index),get_map(j,index))

                    def transform(prod_map, k):
                        if k==-2:
                            filt = self.flXs_m2
                        elif k==-1:
                            filt = self.flXs_m1
                        elif k==0:
                            filt = self.flXs_p0
                        elif k==1:
                            filt = self.flXs_p1
                        elif k==2:
                            filt = self.flXs_p2
                        elif k==3:
                            filt = self.flXs_p3
                        elif k==4:
                            filt = self.flXs_p4
                        else:
                            raise Exception()
                        return 6./5.*self._transform_maps(prod_map, filt[:,:,[radial_index]], self.r_weights[t][[radial_index]])
    
                    def transform_bin(prod_map, k):
                        filt = np.asarray(self.flXs_bin[:,:,[radial_index],k], order='C')
                        return 6./5.*self._transform_maps(None, filt, self.r_weights[t][[radial_index]], lm_map=prod_map)
                    
                    if t=='fNL-loc':
                        if (verb and radial_index==0): print("Computing Q-derivative for fNL-loc")
    
                        # Iterate over both the 11 and 22 pieces
                        for index in [0,1]:
                            Qs[index,q_index] += 2.*transform(mult(-1,+2,index),-1)
                            Qs[index,q_index] += transform(mult(-1,-1,index),+2)
                        q_index += 1

                    elif t=='fNL-eq':
                        if (verb and radial_index==0): print("Computing Q-derivative for fNL-eq")

                        # Iterate over both the 11 and 22 pieces
                        for index in [0,1]:
                            Qs[index,q_index] += 6.*transform(mult(+1,0,index)-mult(-1,+2,index),-1)
                            Qs[index,q_index] += 6.*transform(mult(-1,+1,index)-mult(0,0,index),0)
                            Qs[index,q_index] += 6.*transform(mult(-1,0,index),+1)
                            Qs[index,q_index] -= 3.*transform(mult(-1,-1,index),+2)
                        q_index += 1

                    elif t=='fNL-orth':
                        if (verb and radial_index==0): print("Computing Q-derivative for fNL-orth")
                        
                        # Iterate over both the 11 and 22 pieces
                        for index in [0,1]:
                            Qs[index,q_index] += 18*transform(mult(+1,0,index)-mult(-1,2,index),-1)
                            Qs[index,q_index] += transform(18*mult(-1,+1,index)-24*mult(0,0,index),0)
                            Qs[index,q_index] += 18*transform(mult(-1,0,index),+1)
                            Qs[index,q_index] -= 9*transform(mult(-1,-1,index),+2)
                        q_index += 1
                    
                    elif t=='fNL-orth2':
                        if (verb and radial_index==0): print("Computing Q-derivative for fNL-orth2")
                        p = 27./(743./(7.*(20*np.pi**2.-193.))-21.)
                        
                        # Iterate over both the 11 and 22 pieces
                        for index in [0,1]:
                            Qs[index,q_index] += 2./9.*p*transform(-10*mult(1,1,index)+15.*mult(0,2,index)-6*mult(-1,3,index)+mult(-2,4,index),-2)
                            Qs[index,q_index] -= 2./3.*transform(-(9+5*p)*mult(0,1,index)+3*(3+p)*mult(-1,2,index)+2*p*mult(-2,3,index),-1)
                            Qs[index,q_index] += 2./3.*transform(-(9+10.*p)*mult(0,0,index)+(9+5.*p)*mult(-1,1,index)+5*p*mult(-2,2,index),0)
                            Qs[index,q_index] += transform(2./3.*(9+5.*p)*mult(-1,0,index)-40./9.*p*mult(-2,1,index),1)
                            Qs[index,q_index] += transform(-(3+p)*mult(-1,-1,index)+10./3.*p*mult(-2,0,index),2)
                            Qs[index,q_index] -= 4./3.*p*transform(mult(-2,-1,index),3)
                            Qs[index,q_index] += 1./9.*p*transform(mult(-2,-2,index),4)
                        q_index += 1

                    elif 'neural' in t:
                        n = int(t.split('-')[1])
                        if verb: print("Computing Q-derivative for neural-%d fNL"%n)
                        
                        # Iterate over both the 11 and 22 pieces
                        for index in [0,1]:
                            for iterm in range(self.neural_terms[n]):
                                if not self.neural_cyclic[n]:
                                    Qs[index,q_index] += 6./5.*self.neural_weights[n][iterm]*self._transform_maps(self.utils.multiply(neural_alphas[n][iterm][index],neural_betas[n][iterm][index]),self.gamma_lXs[n][iterm][:,:,[radial_index]],self.r_weights[t][[radial_index]])
                                    Qs[index,q_index] += 6./5.*self.neural_weights[n][iterm]*self._transform_maps(self.utils.multiply(neural_betas[n][iterm][index],neural_gammas[n][iterm][index]),self.alpha_lXs[n][iterm][:,:,[radial_index]],self.r_weights[t][[radial_index]])
                                    Qs[index,q_index] += 6./5.*self.neural_weights[n][iterm]*self._transform_maps(self.utils.multiply(neural_gammas[n][iterm][index],neural_alphas[n][iterm][index]),self.beta_lXs[n][iterm][:,:,[radial_index]],self.r_weights[t][[radial_index]])
                                else:
                                    Qs[index,q_index] += 12./5.*self.neural_weights[n][iterm]*self._transform_maps(self.utils.multiply(neural_alphas[n][iterm][index],neural_betas[n][iterm][index]),self.beta_lXs[n][iterm][:,:,[radial_index]],self.r_weights[t][[radial_index]])
                                    Qs[index,q_index] += 6./5.*self.neural_weights[n][iterm]*self._transform_maps(self.utils.multiply(neural_betas[n][iterm][index],neural_betas[n][iterm][index]),self.alpha_lXs[n][iterm][:,:,[radial_index]],self.r_weights[t][[radial_index]])
                        q_index += 1

                    elif t=='binned':
                        if verb and (radial_index==0): print("Computing Q-derivative for the binned bispectrum")
                            
                        # Group the third k-bins by unordered pair (SHT[F_A F_B] is symmetric in A,B)
                        if not hasattr(self, '_binned_pair_configs'):
                            pair_lists = {}
                            for bin_index in range(len(self.k_triplet_ids)):
                                b1, b2, b3, bin_id = self.k_triplet_ids[bin_index]
                                for binA, binB, binC in [(b1,b2,b3),(b3,b1,b2),(b2,b3,b1)]:
                                    pair_lists.setdefault((min(binA,binB),max(binA,binB)),[]).append([binC,bin_id,self.bin_degeneracy[bin_index]])
                            self._binned_pair_configs = []
                            for pair in sorted(pair_lists):
                                last_bins, counts = np.unique(pair_lists[pair],axis=0,return_counts=True)
                                self._binned_pair_configs.append((pair[0], pair[1], np.ascontiguousarray(last_bins.astype(np.int32)), counts.astype(np.int32)))
                            # Thread split: concurrent narrow SHT workers feeding one in-order assembler
                            self._binned_asm_threads = max(1, self.base.nthreads//4)
                            self._binned_sht_threads = min(8, self.base.nthreads)
                            self._binned_workers = max(1, (self.base.nthreads-self._binned_asm_threads)//self._binned_sht_threads)
                            self._binned_utils = fNL_utils(self._binned_asm_threads, self.N_r, self.base.l_arr.astype(np.int32), self.base.m_arr.astype(np.int32),
                                                           self.ls.astype(np.int32), self.ms.astype(np.int32))

                        def binned_pair_lm(binA, binB, index):
                            prod_map = np.multiply(F_bin_maps[index,binA], F_bin_maps[index,binB])
                            return np.asarray(self.base.to_lm_vec(prod_map, lmax=self.lmax, nthreads=self._binned_sht_threads)[0,self.lminfilt], order='C')

                        # Iterate over pairs and both the 11 and 22 pieces, assembling in a fixed order
                        tasks = [(ipair, index) for ipair in range(len(self._binned_pair_configs)) for index in [0,1]]
                        with ThreadPoolExecutor(self._binned_workers) as executor:
                            futures = deque()
                            next_task = 0
                            while next_task < len(tasks) or len(futures) > 0:
                                while next_task < len(tasks) and len(futures) < 2*self._binned_workers:
                                    ipair, index = tasks[next_task]
                                    futures.append((ipair, index, executor.submit(binned_pair_lm, self._binned_pair_configs[ipair][0], self._binned_pair_configs[ipair][1], index)))
                                    next_task += 1
                                ipair, index, future = futures.popleft()
                                prod_map_lm = future.result()
                                self._binned_utils.assemble_binned_bispectrum_Q(self._binned_pair_configs[ipair][2], self._binned_pair_configs[ipair][3], prod_map_lm, self.flXs_bin, radial_index, self.r_weights[t], Qs[index], q_index)

                        # Update output index
                        q_index += self.n_binned

                    elif t=='isw-lensing':
                        if radial_index >0:
                            q_index += 1
                            continue
                        
                        if (verb and radial_index==0): print("Computing Q-derivative for isw-lensing")
                        
                        # Iterate over both the 11 and 22 pieces
                        for index in [0,1]:
                            
                            ## First term
                            # X = T
                            input_map = 2.*np.real(V_maps[index][0]*V_isw_maps[index].conjugate())
                            Qs[index,q_index,0] = self.base.to_lm(input_map[None],lmax=self.lmax)[0,self.lminfilt]
                            if self.pol:
                                # X = E, B
                                input_map = V_maps[index][1]*V_isw_maps[index].conjugate() - V_maps[index][2]*V_isw_maps[index]
                                output_lm = 0.5*self.base.to_lm_spin(input_map[None],input_map[None].conjugate(),spin=2,lmax=self.lmax)[:,self.lminfilt]
                                Qs[index,q_index,1] = output_lm[0] + output_lm[1]
                                Qs[index,q_index,2] = -1.0j*(output_lm[0] - output_lm[1])
                                    
                            ## Second term
                            # Y = T
                            pref = np.sqrt(self.ls*(self.ls+1.))
                            input_map = U_maps[index][0]*V_isw_maps[index] 
                            out_lm = self.base.to_lm_spin(input_map.conjugate(), input_map, spin=1, lmax=self.lmax)[:,self.lminfilt].copy()
                            Qs[index,q_index,0] += -self.C_lens_weight['TT'][self.ls]*pref*(out_lm[0]-out_lm[1])
                            if self.pol:
                                Qs[index,q_index,1] += -self.C_lens_weight['TE'][self.ls]*pref*(out_lm[0]-out_lm[1])
    
                                # Y = E, B
                                prefP = np.sqrt((self.ls+2.)*(self.ls-1.))
                                prefM = np.sqrt((self.ls-2.)*(self.ls+3.)) 
    
                                # Compute spin-1 transforms
                                input_map = (U_maps[index][1] + 1.0j*U_maps[index][2])*V_isw_maps[index]
                                out_lm1 = self.base.to_lm_spin(input_map, input_map.conjugate(), spin=1, lmax=self.lmax)[:,self.lminfilt]
                                
                                # Compute spin-3 transforms
                                input_map = -(U_maps[index][1] + 1.0j*U_maps[index][2])*V_isw_maps[index].conjugate()                        
                                out_lm3 = self.base.to_lm_spin(input_map, input_map.conjugate(), spin=3, lmax=self.lmax)[:,self.lminfilt]
    
                                # Assemble output
                                diff_lm = prefP*(out_lm1[0]-out_lm1[1]) + prefM*(out_lm3[0]-out_lm3[1])
                                sum_lm = prefP*(out_lm1[0]+out_lm1[1]) + prefM*(out_lm3[0]+out_lm3[1])
                                Qs[index,q_index,0] += 0.5*self.C_lens_weight['TE'][self.ls]*diff_lm
                                Qs[index,q_index,1] += 0.5*self.C_lens_weight['EE'][self.ls]*diff_lm
                                Qs[index,q_index,2] += -1.0j*0.5*self.C_lens_weight['BB'][self.ls]*sum_lm
                                del out_lm1, out_lm3, diff_lm, sum_lm, prefP, prefM
                            
                            ## Third term
                            input_map = U_maps[index][0]*V_maps[index][0].conjugate()
                            if not self.pol:
                                input_map = U_maps[index][0]*V_maps[index][0].conjugate()
                                Qs[index,q_index,0] += -self.C_Tphi[self.ls]*np.sqrt(self.ls*(self.ls+1.))*np.sum(np.array([1,-1])[:,None]*self.base.to_lm_spin(input_map, input_map.conjugate(), spin=1,lmax=self.lmax)[:,self.lminfilt],axis=0)
                            else: 
                                input_map = 2.*U_maps[index][0]*V_maps[index][0].conjugate()
                                input_map += (U_maps[index][1] + 1.0j*U_maps[index][2])*V_maps[index][1].conjugate() + (-U_maps[index][1].conjugate() + 1.0j*U_maps[index][2].conjugate())*V_maps[index][2]
                                out_lm = np.sqrt(self.ls*(self.ls+1.))*np.sum(np.array([1,-1])[:,None]*self.base.to_lm_spin(input_map, input_map.conjugate(), spin=1,lmax=self.lmax)[:,self.lminfilt],axis=0)
                                Qs[index,q_index,0] += -0.5*self.C_Tphi[self.ls]*out_lm
                                Qs[index,q_index,1] += -0.5*self.C_Ephi[self.ls]*out_lm
                                del out_lm
                        q_index += 1
                    
            if weighting=='Ainv' and verb: print("Applying S^-1 weighting to output")
            for findex in range(2):
                self._weight_Q_maps(Qs[findex], weighting)
            return Qs.reshape(2,self.total_size,-1)

        # Compute Q3 maps
        if verb: print("\n# Computing Q3 map for S^-1 weighting")
        Q3_Sinv = compute_Q3('Sinv')
        if verb: print("\n# Computing Q3 map for A^-1 weighting")
        Q3_Ainv = compute_Q3('Ainv')

        # Assemble Fisher matrix
        if verb: print("\n# Assembling Fisher matrix\n")

        # Compute Fisher matrix as an outer product
        fish = self._assemble_fish(Q3_Sinv, Q3_Ainv, sym=False)
        if verb: print("\n# Fisher matrix contribution %d computed successfully!"%seed)
        
        return fish
        
    def compute_fisher(self, N_it, verb=False):
        """
        Compute the Fisher matrix using N_it realizations. These are run in serial (since the code is already parallelized).
        
        For high-dimensional problems, it is usually preferred to split the computation across a cluster with MPI, calling compute_fisher_contribution for each instead of this function.
        """
        # Initialize output
        fish = np.zeros((self.total_size,self.total_size))
        
        # Iterate over N_it seeds
        for seed in range(N_it):
            print("Computing Fisher contribution %d of %d"%(seed+1,N_it))
            fish += self.compute_fisher_contribution(seed, verb=verb*(seed==0))/N_it
        
        # Store matrix in class attributes
        self.fish = fish
        self.inv_fish = np.linalg.inv(fish)

        return fish
    
    ### WRAPPER
    def Bl_full(self, data, fish=[], include_linear_term=True, verb=False, input_type='map'):
        """
        Compute the quasi-optimal bispectrum estimator. This is a wrapper of Bl_numerator, including the Fisher matrix multiplication.
        
        The code either uses pre-computed Fisher matrices or reads them in on input. 
        
        We can also optionally switch off the linear terms.
        """
        if verb: print("")

        if len(fish)!=0:
            self.fish = fish
            self.inv_fish = np.linalg.inv(fish)

        if not hasattr(self,'inv_fish'):
            raise Exception("Need to compute Fisher matrix first!")
        
        # Compute numerator
        Bl_num = self.Bl_numerator(data, verb=verb, include_linear_term=include_linear_term, input_type=input_type)

        # Apply normalization
        Bl_out = np.matmul(self.inv_fish,Bl_num)

        # Create output dictionary
        Bl_dict = {}
        index = 0
        # Iterate over fields
        for t in self.templates:
            Bl_dict[t] = Bl_out[index]
            index += 1
            
        return Bl_dict