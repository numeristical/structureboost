# cython: language_level=3

import numpy as np
from .pdf_discrete import PdfDiscrete, crps_rows
import warnings

cimport numpy as np
np.import_array()
cimport cython

class PdfGroup(object):
    """Represents a group of PdfDiscrete objects with the same bin points.

    This is the output of the `predict_distributions` method for the
    associated probabilistic regression models.

    The underlying PdfDiscrete objects can be referenced by index, e.g.

    >> pdfg = PdfGroup(...)
    >> pdf_5 = pdfg[5]
    >> pdf_5.plot_density() ## or whatever you want to do

    Parameters
    ----------

    binvec : np.array-like
        The bin points which represent the discrete intervals over which the
        probability density is defined.  Should be given in ascending order.
        A binvec with n points implies n-1 distinct intervals with the given
        probabilities / (probability densities).

    probvec : np.array-like
        The corresponding probabilities of each interval, in a matrix where the rows
        represent the individual distribtions.  Can be set to None
        if densities are provided instead.  Only one of probmat and densitymat
        should be provided.

    densitymat : np.array-like
        The corresponding densities of each interval, in a matrix where the rows
        represent the individual distribtions.  Will be ignored if the
        probmat is provided, but is necessary if not provided.

    ptol : float, default is 1e-6
        The tolerance used when checking if the probabilities sum to 1.

    check_sum : bool, default is True
        Whether or not to check that the probabilities sum to 1.  Default is
        True.  Can be turned off for computational efficiency.
"""
    def __init__(self, binvec, probmat=None, densitymat=None,
                ptol=1e-6, check_sum=True):
        self.binvec = np.array(binvec)
        self.num_bins = len(binvec)-1
        if probmat is not None:
            self.probmat = probmat
            if probmat.shape[1]!=self.num_bins:
                warnings.warn('Number of probabilities does not match number of bins.')
            if check_sum:
                if not np.allclose(np.abs(np.sum(self.probmat, axis=1)),1.0,ptol,ptol):
                    warnings.warn('The Probabilities do not sum to 1.')
            self.bin_widths = self.binvec[1:] - self.binvec[:-1]
            # computed from probmat on first use (see the densitymat property)
            self._densitymat = None
            if densitymat is not None:
                warnings.warn('Both probs and densities given, ignoring densities.')
        elif densitymat is not None:
            if densitymat.shape[1]!=self.num_bins:
                warnings.warn('Number of columns of densitymat does not match number of bins.')
            self.densitymat = densitymat
            self.bin_widths = self.binvec[1:] - self.binvec[:-1]
            self.probmat = self.densitymat * self.bin_widths
            if check_sum:
                if not np.allclose(np.abs(np.sum(self.probmat, axis=1)),1.0,ptol,ptol):
                    warnings.warn('The Probabilities do not sum to 1.')
        self.bin_midpts = (self.binvec[:-1]+self.binvec[1:])/2
        self.support_min, self.support_max = self.binvec[0], self.binvec[-1]
        self.pdf_list = None
        self.cum_prob_mat = None

    @property
    def densitymat(self):
        """Density of each bin, for each row: probmat / bin widths.

        Computed when first needed when the group was created from
        probabilities, since many uses (e.g. training Coarsage) never
        need it."""
        d = self.__dict__.get('_densitymat')
        if d is None:
            # objects pickled before this was a property store it directly
            d = self.__dict__.get('densitymat')
        if d is None and getattr(self, 'probmat', None) is not None:
            d = self.probmat / self.bin_widths
            self._densitymat = d
        return d

    @densitymat.setter
    def densitymat(self, value):
        self.__dict__.pop('densitymat', None)
        self._densitymat = value

    def calculate_cum_prob_mat(self):
        nrows = self.probmat.shape[0]
        self.cum_prob_mat = np.cumsum(np.hstack((np.zeros(nrows).reshape(-1,1), 
                                    self.probmat)), axis=1)

    def make_pdf_list(self, check=False):
        self.pdf_list = [PdfDiscrete(self.binvec, self.probmat[i,:], check_sum=False)
                         for i in range(self.probmat.shape[0])]

    def __getitem__(self, arg):
        if self.pdf_list is None:
            return(PdfDiscrete(self.binvec, self.probmat[arg,:]))
        else:
            return(self.pdf_list[arg])

    def _check_y(self, y_test):
        y_test = np.asarray(y_test, dtype=float).reshape(-1)
        if len(y_test) != self.probmat.shape[0]:
            raise ValueError(f"got {len(y_test)} values for "
                             f"{self.probmat.shape[0]} distributions")
        return y_test

    def densities(self, y_test):
        """Density of each distribution at the matching value of `y_test`.

        Zero outside the support; a value on a bin point gets the density of
        the bin to its right, except the last bin point, which belongs to the
        last bin.
        """
        y_test = self._check_y(y_test)
        bin_ind = np.digitize(y_test, self.binvec)
        bin_ind[y_test == self.support_max] = self.num_bins
        inside = (bin_ind >= 1) & (bin_ind <= self.num_bins)
        out = np.zeros(len(y_test))
        rows = np.flatnonzero(inside)
        out[rows] = self.densitymat[rows, bin_ind[rows] - 1]
        return out

    def log_loss(self, y_test, eps=1e-16):
        """Mean negative log density of `y_test`, with densities floored at `eps`."""
        return -np.mean(np.log(np.maximum(self.densities(y_test), eps)))

    def crps(self, y_test):
        """CRPS (Continuous Ranked Probability Score) of each distribution
        against the matching value of `y_test`, as an array.

        CRPS = integral of (F(x) - 1{x >= y})^2 dx, computed exactly for the
        piecewise-uniform density, including values outside the support.
        """
        return crps_rows(self.binvec, self.probmat, self._check_y(y_test))

    def crps_mean(self, y_test, eps=None):
        """Mean CRPS over the distributions; see `crps`.  `eps` is unused and
        kept for backward compatibility."""
        return np.mean(self.crps(y_test))

    def mean(self):
        "Returns an array of means of the associated pdfs"
        return self.probmat @ self.bin_midpts

    def median(self):
        "Returns an array of medians of the associated pdfs"
        return self.quantile(.5)

    def quantile(self, val):
        "Returns the `val`th quantile of the associated pdfs"
        if val == 0:
            return np.full(self.probmat.shape[0], self.binvec[0])
        if val == 1:
            return np.full(self.probmat.shape[0], self.binvec[-1])
        return self._quantiles_mat(np.array([val], dtype=float))[:, 0]

    def quantiles(self, vals):
        "Returns a matrix with the specified quantiles of the associated pdfs"
        return self._quantiles_mat(np.asarray(vals, dtype=float).reshape(-1))

    def _quantiles_mat(self, qvals):
        """Quantiles of every row (rows x len(qvals)): the CDF is inverted
        linearly within the bin where it crosses each value, as in
        PdfDiscrete.quantiles."""
        if self.cum_prob_mat is None:
            self.calculate_cum_prob_mat()
        cum = self.cum_prob_mat
        nrows, last_bin = cum.shape[0], self.num_bins - 1
        rows = np.arange(nrows)
        out = np.empty((nrows, len(qvals)))
        for k, q in enumerate(qvals):
            # number of CDF points <= q, i.e. np.digitize(q, row) for each row
            bin_lp = np.minimum((cum <= q).sum(axis=1) - 1, last_bin)
            with np.errstate(divide='ignore', invalid='ignore'):
                out[:, k] = (self.binvec[bin_lp] + self.bin_widths[bin_lp]
                             * (q - cum[rows, bin_lp])
                             / self.probmat[rows, bin_lp])
        return out

    def test_between_quantiles(self, test_vals, q_left, q_right):
        "Returns boolean array indicating inclusion of test values between quantiles"
        if self.pdf_list is None:
            self.make_pdf_list()
        return((test_vals>=self.quantile(q_left)) & (test_vals<=self.quantile(q_right)))

    def test_in_pred_regions(self, test_vals, alpha):
        if self.pdf_list is None:
            self.make_pdf_list()
        return(test_in_pred_regions(test_vals, self.pred_regions(alpha)))

    def quantile_widths(self, q_left, q_right):
        if self.pdf_list is None:
            self.make_pdf_list()
        return(self.quantile(q_right)-self.quantile(q_left))


    def pred_region_sizes(self, coverage):
        if self.pdf_list is None:
            self.make_pdf_list()
        prs = self.pred_regions(coverage)
        return(np.array([size_of_pred_region(pr) for pr in prs]))


    def pred_regions(self, coverage):
        if self.pdf_list is None:
            self.make_pdf_list()
        return(np.array([pdf.pred_region(coverage) for pdf in self.pdf_list], dtype=object))

    def bins_to_probs(self, new_binpt_vec, eps=1e-16):
        """Assumes new_binpt_vec contains same first and last point"""
        no_new_binpts = np.all(np.isin(new_binpt_vec, self.binvec))
        numrows = self.densitymat.shape[0]
        if not no_new_binpts:
            finebins = np.union1d(self.binvec, new_binpt_vec)
            bigmat = explode_densities(self.densitymat, self.binvec, finebins)
            fbw = np.diff(finebins)
            bigmat = bigmat*fbw
            bigmat = np.cumsum(bigmat,axis=1)
        else:
            finebins=self.binvec
            bigmat = np.cumsum(self.probmat, axis=1)
        indices = (np.argwhere(np.isin(finebins, new_binpt_vec)).reshape(-1)-1).tolist()
        new_probs = np.diff(bigmat[:,indices[1:]], axis=1, prepend=0)
        new_probs = np.maximum(new_probs, eps)
        new_probs = new_probs/np.sum(new_probs, axis=1).reshape(-1,1)
        return(new_probs)


def test_in_pred_regions(test_vals, regions):
    return(np.array([np.any([((test_vals[i]>=interval[0]) and (test_vals[i]<=interval[1]))
                     for interval in regions[i]]) 
                        for i in range(len(test_vals))]))


def log_loss_pdf(y_true, pdf_set):
    """This computes the log loss for a truth set and a DensitySet object"""
    return pdf_set.log_loss(y_true)

def crps_mean(y_true, pdf_set):
    """This computes the mean CRPS for a truth set and a PdfGroup object"""
    return pdf_set.crps_mean(y_true)

def size_of_pred_region(pr):
    return(np.sum([x[1]-x[0] for x in pr]))


def test_between_quantiles_pdf(test_vals, pdf_set, q_left, q_right):
    """Tests inclusion of the test_vals in the interval defined by the given quantiles"""
    return(pdf_set.test_between_quantiles(test_vals, q_left, q_right))

@cython.boundscheck(False)  # Deactivate bounds checking
@cython.wraparound(False)   # Deactivate negative indexing.
def explode_densities(np.ndarray[double, ndim=2] densitymat, 
                               np.ndarray[double] density_binpts, 
                               np.ndarray[double] fine_binpts):

    cdef long num_rows = densitymat.shape[0]
    cdef long num_fine_bins = len(fine_binpts)-1
    cdef np.ndarray[double, ndim=2] fine_densitymat=np.zeros((num_rows, num_fine_bins))
    cdef long dens_ptr =0
    cdef long row_ptr, fine_ptr
    
    for fine_ptr in range(num_fine_bins):
        for row_ptr in range(num_rows):            
            fine_densitymat[row_ptr, fine_ptr] = densitymat[row_ptr, dens_ptr]
        if fine_binpts[fine_ptr+1] >= density_binpts[dens_ptr+1]:
            dens_ptr+=1
    return fine_densitymat

