# cython: language_level=3

from .structure_gb_multi import StructureBoostMulti, get_one_hot_mat, c_crps_disc_link_der_12_vec_sp
from .structure_gb_multi import crps_exact_link_der_12, run_row_blocks
from .structure_gb_multi import c_str_entropy_link_der_12_vec_sp, c_entropy_link_der_12_vec_sp
from .structure_dt_multi import StructureDecisionTreeMulti
from .pdf_discrete import PdfDiscrete, get_part, chain_partition, get_pdf_from_data
from .pdf_group import PdfGroup, log_loss_pdf, crps_mean
from .structure_gb import get_basic_config, default_config_dict
import numpy as np
import pandas as pd
import warnings

cimport numpy as np
np.import_array()
cimport cython
from libc.math cimport log as clog
from libc.math cimport exp, log, INFINITY


class Coarsage(StructureBoostMulti):
    """Coarse Adjustment Boosting for Nonparametric Probabilistic Regression.

    This method is to be used with a numerical target when you wish to have a
    full predicted probability density conditional on the features.

    Parameters
    ----------

    num_trees : integer
        The number of trees to use in each forest. If used in
        conjunction with early stopping, this will be the maximum number
        of trees considered.

    feature_configs : dict
        A dictionary that contains the specifications for each feature in
        the models (as in a standard StructureBoost model).  StructureBoost
        allows an unusual amount of flexibility
        which necessitates a more complicated configuration. See
        https://structureboost.readthedocs.io/en/latest/feat_config.html
        for details.

    binpt_method : str, default is 'auto'
        How to choose the intervals (bin endpoints) for the coarse learners.
        Default is 'auto', which means a random set of quantiles (of size
        binpt_sample_size) is chosen from the training data, and the interval 
        endpoints are chosen between those values (using the method indicated
        by `bin_interp`).  Other options are `fixed` (a given set of intervals
        is used for each forest), `fixed-rss` (a random sample of a fixed
        set of endpoints is used) or `atomic`.

        `atomic` is for a discrete target whose possible values are known:
        give `binpt_vec` as the cut points between consecutive values (for
        example the midpoints), so that each value has its own fine bin.  It
        differs from `fixed-rss` in two ways, which let it learn a value
        that carries much of the probability (such as zero rainfall, or a
        margin of 3 in football):

        * The starting distribution is the frequency of each value in
          y_train, mixed with weight `atomic_init_mix` with a histogram on
          random coarse bins (split within a bin by width), so that values
          not seen in y_train keep some probability.
        * A share `1 - atomic_uniform_frac` of each tree's interior cut
          points is drawn at random quantiles of y_train, each moved to the
          cut point just above its value, so a common value is isolated in
          most trees.  The rest are drawn uniformly from the unused cut
          points, as in `fixed-rss`.

    binpt_vec : list-like, default is None
        The set of binpts to use for the 'fixed', 'fixed-rss' or 'atomic'
        methods of bin point selection.  Ignored if `binpt_method` is 'auto'.

    num_coarse_bins: int, default is 40
        The number of points to use in creating intervals for the coarse
        learners.  Ignored if the `binpt_method` is 'fixed'.

    loss_fn : str, Default is 'log_loss_str'
        The loss function to use for the gradients. Options are `log_loss',
        'log_loss_str', 'crps' and 'crps_disc'.  Default is 'log_loss_str' which 
        ues a "structured entropy" loss that helps regularize by recognizing 
        that the numerical target has an ordinal structure.  It is configured with
        two parameters, the 'singleton_weight' and the 'structure_block_size'.
        Option 'log_loss' will use the standard log loss wherein all incorrect
        bins are treated identically.  Option 'crps' uses the exact Continuous
        Ranked Probability Score of the predicted (piecewise-uniform) density
        at the true target value.  Option 'crps_disc' is an older, approximate
        version, where the distribution is treated as having point masses at
        the midpoints of each tree's intervals and the target is moved to the
        midpoint of its interval; it is kept so that existing models reproduce.

    singleton_weight : float, default is 0.4
        When using structured entropy loss, how much to weight the singleton 
        partition.  Numbers closer to 1 give less "partial credit" for being close.
        Setting this equal to 1 reverts to the standard cross-entropy loss. Used
        only if loss_fn = 'log_loss_str'. Default is 0.4.

    structure_block_size : int, default is None
        Used only if loss_fn = 'log_loss_str'. When using structured entropy loss,
        this determines how far away the
        "partial credit" kicks in (similar to a kernel width).  Smaller values
        will behave closer to the standard cross-entropy and larger values
        will begin to give "partial credit" further away.  The min value is 2
        and the maximum value is the number of bins-1.  Default is None, which
        means the algorithm will choose a value automatically. Currently this
        is done by taking a quarter of the number of coarse bins, rounded.

    bin_interp : str, Default is 'runif'
        How to create the bin points from the randomly chosen target values
        when `binpt_method` is 'auto'.  Default is 'runif' which means we
        draw uniformly in the space between neighboring values.  Option 'midpt'
        means you simply choose the midpoint between the two neighboring values.

    range_extension : str, default is 'quantile_frac'
        How (and if) to extend the range of support beyond the values seen in the 
        training data.  Considered only if `binpt_method` is 'auto'.  Default
        is `quantile_frac` which means we find the size of the quantile range 
        determined by the first two values in `range_ext_param`, multiply that
        value by the third given number, and add a bin of that size to either end.

    range_ext_param : tuple/list of float, default is (.25,.75,.25)
        Three values used to determine how large the additional bins should
        be on each side.  Default is .25, .75, .25 which means that the IQR
        (inter-quartile range) of the training data is computed, and its
        width is multiplied by .25.

    max_depth : int
        The maximum depth to use when building trees for the coarse classifier.
        Required.  Smaller values are more likely to underfit and 
        larger values more likely to overfit.

    learning_rate : float, default is .02
        The "step size" to take when adding each new tree to the model.
        We recommend using a relatively low learning rate combined with
        early stopping.

    binpt_growth_wait : int, default is 0
        How many iterations to wait between "growth" steps (where you sample
        potentially new bin pts).  The default of 0 means you sample new points
        every step; a setting of 4 grows every fifth step.  Waiting longer
        keeps the resolution from growing too quickly, which can slow down
        the training.  Growth stops once the fine grid reaches
        `max_resolution` bins.

    max_resolution : int, default is 3000
        The most bins the fine grid (the union of every tree's bin points)
        may have.  Once it is reached, later trees draw their bin points from
        the existing grid instead of sampling new ones.

    initial_growth_steps : int, default is 2
        The number of growth steps to take initially (regardless of the setting
        of bin_growth_wait). The default is 2.  It is recommended to keep this
        parameter at least 2.

    subsample : float or int, default is 1
        The share of training rows (a float between 0 and 1) or the
        number of rows (an integer above 1) used to build each tree.

    replace : bool, default is False
        Whether each tree's rows are drawn with replacement, as in the
        bootstrap.  The default, False with subsample=1, builds every
        tree on all the training rows.  In versions up to 0.9.1 the default
        was True, so each tree saw a bootstrap sample (about 63% distinct
        rows); in experiments on protein, power and sports scores, using
        every row was as good or better, at about 1.3-1.5 times the fit
        time.  Pass replace=True to reproduce older models.

    num_threads : int, default is 1
        Number of threads used to update the predicted distributions after
        each tree and for the row-by-row work in the gradients.  These
        steps work row by row and release the GIL, so values up to the
        number of cores can speed up training on large data.  Results do
        not depend on it.  (Tree building itself is not threaded.)

    reg_scale : 'auto', float or None, default is 'auto'
        Multiplies `reg_lambda` and `gamma` before they are used.  With the
        CRPS losses ('crps' and 'crps_disc') the gradients and their Hessian
        stand-in are in units of the target, so a fixed `reg_lambda`
        regularizes a target with a small spread far more heavily than one
        with a large spread (with a target in [0.975, 1] the model barely
        learns).  'auto' uses the standard deviation of `y_train` for the
        CRPS losses and 1 for the log losses (whose gradients have no
        units), so that `reg_lambda` and `gamma` are per unit of the
        target's standard deviation and a model fit on c * y is the model
        fit on y, scaled by c.  None or 1 gives the earlier behavior.
        The value used is stored in `reg_scale_` after fitting.

    atomic_init_mix : float, default is 0.2
        For binpt_method='atomic': the weight of the coarse histogram in
        the starting distribution (the rest is the frequency of each value
        in y_train).  0 starts from the frequencies alone, which gives
        unseen values only the floor probability.

    atomic_uniform_frac : float, default is 0.5
        For binpt_method='atomic': the share of each tree's interior cut
        points drawn uniformly; the rest are drawn at quantiles of y_train.
        1 draws them all uniformly, as `fixed-rss` does.

    Other params are as in the main StructureBoost object and apply to the
    coarse learners.


    References
    ----------

    Lucena, B. To appear
    """

    def __init__(self, num_trees,
                 max_depth,
                 feature_configs=None,
                 binpt_method='auto',
                 binpt_vec=None,
                 num_coarse_bins=40,
                 loss_fn=None,
                 loss_for_stopping=None,
                 structure_block_size=None,
                 singleton_weight=.4,
                 max_resolution=3000,
                 bin_interp='runif',
                 range_extension='quantile_frac',
                 range_ext_param=(.25,.75,.25),
                 learning_rate=.02,
                 binpt_growth_wait=0,
                 initial_growth_steps=2,
                 replace=False, min_size_split=25,
                 subsample=1,
                 gamma=0, reg_lambda=1, feat_sample_by_tree=1,
                 feat_sample_by_node=1,
                 random_seed=0, initial_model=None,
                 na_unseen_action='weighted_random',
                 prec_digits=6, default_configs=None, num_threads=1,
                 reg_scale='auto', atomic_init_mix=0.2,
                 atomic_uniform_frac=0.5):
        self.num_trees = num_trees
        self.reg_scale = reg_scale
        self.num_threads = num_threads
        self.num_trees_for_prediction = num_trees
        self.num_coarse_bins = num_coarse_bins
        self.feature_configs = feature_configs
        self.binpt_method = binpt_method
        self.bin_interp = bin_interp
        self.binpt_vec = binpt_vec
        self.loss_fn = 'log_loss_str' if loss_fn is None else loss_fn
        if self.loss_fn not in ['crps','crps_disc','log_loss','log_loss_str']:
            warnings.warn("Loss fn not recognized")
        if loss_for_stopping is None:
            self.loss_for_stopping = ('crps' if self.loss_fn in ('crps', 'crps_disc')
                                      else 'log_loss')
        else:
            self.loss_for_stopping = loss_for_stopping
        if self.loss_for_stopping not in ['log_loss','crps']:
            warnings.warn("Loss for stopping must be 'log_loss' or 'crps'")
        self.structure_block_size=structure_block_size
        self.singleton_weight=singleton_weight
        self.max_resolution=max_resolution
        self.binpt_growth_wait=binpt_growth_wait
        self.initial_growth_steps = initial_growth_steps
        self.subsample=subsample
        self.replace=replace
        self.min_size_split=min_size_split
        self.max_depth=max_depth
        self.gamma=gamma
        self.reg_lambda=reg_lambda
        self.feat_sample_by_tree=feat_sample_by_tree
        self.feat_sample_by_node=feat_sample_by_node
        self.learning_rate=learning_rate
        self.random_seed=random_seed
        self.initial_model=initial_model
        self.na_unseen_action=na_unseen_action
        if self.binpt_method=='fixed_rss':
            self.binpt_method='fixed-rss'
        if self.binpt_method not in ['fixed-rss', 'fixed','auto', 'atomic']:
            raise ValueError('unknown binpt_method')
        if self.binpt_method=='atomic':
            if binpt_vec is None:
                raise ValueError("binpt_method='atomic' needs binpt_vec")
            if not (0 <= atomic_init_mix <= 1):
                raise ValueError("atomic_init_mix must be in [0, 1]")
            if not (0 <= atomic_uniform_frac <= 1):
                raise ValueError("atomic_uniform_frac must be in [0, 1]")
        self.atomic_init_mix = atomic_init_mix
        self.atomic_uniform_frac = atomic_uniform_frac
        if self.structure_block_size is None:
            if self.binpt_method=='fixed':
                self.structure_block_size = int(np.round((len(self.binpt_vec)-1)/4))
            else:
                self.structure_block_size = int(np.round((self.num_coarse_bins)/4))

        if self.structure_block_size>=self.num_coarse_bins:
            raise ValueError("structure_block_size must be strictly < num_coarse_bins")
        self.range_extension = range_extension
        if self.binpt_method in ('fixed-rss', 'atomic'):
            self.range_extension='none'
        self.range_ext_param = range_ext_param
        if self.binpt_method=='fixed':
            self.range_extension='none'
        if feature_configs is not None:
            self.feature_configs = feature_configs.copy()
            self._process_feature_configs()
            self.feat_list_full = list(self.feature_configs.keys())
        else:
            self.feature_configs=None
        self.prec_digits = prec_digits
        if default_configs is None:
            self.default_configs = default_config_dict()

    def analyze_y_train(self, y_train):
            self.unique_y = np.unique(y_train)
            self.num_uv = len(self.unique_y)
            self.y_max_train = np.max(y_train)
            self.y_min_train = np.min(y_train)

    def _process_y_data(self, y_data):
        if type(y_data) == pd.Series:
            y_data = y_data.to_numpy().astype(float)
        elif type(y_data) == np.ndarray:
            y_data = y_data.astype(float)
        return(y_data)

    def _get_initial_pred(self, X_train, y_train):
        if self.initial_model is not None:
            return(self.initial_model.predict_distributions(X_train))
        else:
            init_bin_pts = self.get_bin_pts(y_train, random_seed=2**32-1-self.random_seed)
            self.init_pdf = get_pdf_from_data(init_bin_pts, y_train)
            if self.binpt_method=='atomic':
                self.init_pdf = self._atomic_init_pdf(y_train, self.init_pdf)
            return(PdfGroup(binvec = self.init_pdf.binvec,
                probmat = np.tile(self.init_pdf.probvec, (X_train.shape[0],1))))

    def _atomic_init_pdf(self, y_train, hist_pdf):
        """The starting distribution for binpt_method='atomic': the
        frequency of each value (each fine bin of binpt_vec) in y_train,
        mixed with weight atomic_init_mix with the coarse histogram."""
        edges = np.asarray(self.binpt_vec, dtype=float)
        counts = np.histogram(y_train, bins=edges)[0].astype(float)
        freq = counts / counts.sum()
        hist = hist_pdf.add_binpts(edges).probvec
        w = self.atomic_init_mix
        p = (1 - w) * freq + w * hist
        return PdfDiscrete(edges, p / p.sum())

    def _atomic_bin_pts(self, y_train, no_growth_mode=False):
        edges = np.asarray(self.binpt_vec, dtype=float)
        cand = edges[1:-1]
        if no_growth_mode:
            cand = np.intersect1d(cand, self.binpt_vec_final)
        k = min(self.num_coarse_bins - 1, len(cand))
        n_q = int(round(k * (1 - self.atomic_uniform_frac)))
        q = np.quantile(y_train, np.random.uniform(size=n_q))
        # the cut point just above each sampled value
        idx = np.searchsorted(cand, q, side='right')
        pts = np.unique(cand[np.minimum(idx, len(cand) - 1)])
        need = k - len(pts)
        if need > 0:
            pts = np.union1d(pts, np.random.choice(np.setdiff1d(cand, pts),
                                                   need, replace=False))
        return np.unique(np.concatenate(([edges[0]], pts, [edges[-1]])))

    def _update_curr_answer(self, curr_answer, X_train, index):
        if (index>0):
            delta_mat = self.dec_tree_list[index-1].predict(X_train)
            new_answer = self._apply_tree_updates(
                curr_answer, [delta_mat], [self.binpt_vec_list[index-1]])
            if curr_answer is not self.initial_pred:
                # the old matrices are no longer needed; free them before
                # the next tree is built
                curr_answer.probmat = None
                curr_answer.densitymat = None
                curr_answer.logprobmat = None
            curr_answer = new_answer
        return(curr_answer)

    def _update_valid_answer(self, curr_valid_answer, X_valid, index):
        # The validation predictions are only scored at evaluation steps, so
        # the trees since the last one are applied together, in one pass.
        # This gives the same result as applying them one at a time.
        if self._is_eval_step(index):
            first = self._valid_trees_applied
            if index > first:
                delta_list = [self.dec_tree_list[j].predict(X_valid)
                              for j in range(first, index)]
                binvec_list = [self.binpt_vec_list[j] for j in range(first, index)]
                curr_valid_answer = self._apply_tree_updates(
                    curr_valid_answer, delta_list, binvec_list)
                self._valid_trees_applied = index
        return(curr_valid_answer)

    def _apply_tree_updates(self, answer, delta_list, binvec_list):
        """Add trees' updates to a PdfGroup's log-probabilities.

        Each tree's update for a row is a value per coarse bin; it is added
        to the log-probability of every fine bin inside that coarse bin, on
        the grid refined by the tree's bin points, and the row renormalized.
        """
        logprob = getattr(answer, 'logprobmat', None)
        if logprob is None:
            with np.errstate(divide='ignore'):
                logprob = np.log(answer.probmat)
        new_binvec, new_logprob, new_prob = apply_tree_updates(
            logprob, answer.binvec, delta_list, binvec_list,
            self.learning_rate, num_threads=getattr(self, 'num_threads', 1))
        new_answer = PdfGroup(binvec=new_binvec, probmat=new_prob,
                              check_sum=False)
        new_answer.logprobmat = new_logprob
        return new_answer

    def process_curr_answer(self, curr_answer):
        return curr_answer

    def _compute_loss(self, y_true, pred):
        if self.loss_for_stopping=='crps':
            return(crps_mean(y_true, pred))
        else:
            return(log_loss_pdf(y_true, pred))

    def compute_gh_mat(self, y_train, curr_answer, index):
        # Bin the y-values according to the bins for this specific tree
        curr_binpts = self.binpt_vec_list[index]
        if self.loss_fn=='crps':
            # works on the fine-level density and the real-valued y directly
            return crps_exact_link_der_12(y_train, curr_answer.binvec,
                                          curr_answer.probmat, curr_binpts,
                                          getattr(self, 'num_threads', 1))
        curr_num_classes = len(curr_binpts)-1
        y_bin = (np.digitize(y_train, curr_binpts) -1 
                    -(y_train==curr_binpts[-1])).astype(np.int32)
        curr_answer_bin_probs = coarse_bin_probs(
            curr_answer.probmat, curr_answer.binvec, curr_binpts,
            num_threads=getattr(self, 'num_threads', 1))
        
        if self.loss_fn=='crps_disc':
            curr_bin_midpts = (curr_binpts[1:] + curr_binpts[:-1])/2
            y_g_h_mat = c_crps_disc_link_der_12_vec_sp(y_bin, curr_answer_bin_probs,
                                                curr_bin_midpts)
            return y_g_h_mat

        elif self.loss_fn=='log_loss':
            self.ts_dict = None
            y_g_h_mat = c_entropy_link_der_12_vec_sp(y_bin, curr_answer_bin_probs,
                                                np.ones(len(y_train)))
            return y_g_h_mat
        elif self.loss_fn=='log_loss_str':
            self.stride_list = list(range(self.structure_block_size, self.structure_block_size+1))
            pl = []
            for i in self.stride_list:
                pl = pl+chain_partition(curr_num_classes,i)
            ts={}
            ts['partition_type']='fixed'
            ts['partition_list'] = pl
            ts['singleton_weight'] = self.singleton_weight
            ts['partition_weight_vec'] = np.ones(len(pl))*(1-self.singleton_weight)/len(pl)
            self.ts_dict=ts
            self.part_weight_vec = np.array(self.ts_dict['partition_weight_vec'])
            self.rpt = self._create_rpt_from_list(self.ts_dict['partition_list'], curr_num_classes)
            y_g_h_mat = c_str_entropy_link_der_12_vec_sp(y_bin, curr_answer_bin_probs,
                                                np.ones(len(y_train)),
                                        self.part_weight_vec, self.rpt)
            if self.singleton_weight>0:
                y_g_h_mat_reg = c_entropy_link_der_12_vec_sp(y_bin, curr_answer_bin_probs,
                                                np.ones(len(y_train)))
                y_g_h_mat = y_g_h_mat + self.singleton_weight*y_g_h_mat_reg
            return y_g_h_mat
        else:
            warnings.warn(f"Loss fn: {self.loss_fn} not recognized")

    def _create_rpt_from_list(self, partition_list, num_classes):
        num_part = len(partition_list)
        max_part_size = np.max(np.array([len(qq) for qq in partition_list]))
        rpt = np.zeros((num_part, max_part_size, num_classes), dtype=np.int32)
        flat_list = [j for sl in partition_list for i in sl for j in i]
        min_val, max_val = np.min(flat_list), np.max(flat_list)
        if (min_val<0) or (max_val>num_classes-1):
            w_str = "Elements of partition must be >=0 and <=(num_classes-1). "
            w_str+= "Results may be unexpected."
            warnings.warn(w_str)
        for i in range(num_part):
            for j in range(len(partition_list[i])):
                for k in partition_list[i][j]:
                        rpt[i,j,k]=1
        return(rpt)

    def _get_reg_scale(self, y_train):
        """The factor applied to reg_lambda and gamma (see `reg_scale`)."""
        rs = getattr(self, 'reg_scale', None)
        if rs is None:
            return 1.0
        if isinstance(rs, str):
            if rs != 'auto':
                raise ValueError("reg_scale must be 'auto', a number or None")
            if self.loss_fn not in ('crps', 'crps_disc'):
                return 1.0
            sd = float(np.std(np.asarray(y_train, dtype=float)))
            return sd if sd > 0 else 1.0
        rs = float(rs)
        if not rs > 0:
            raise ValueError("reg_scale must be positive")
        return rs

    def _add_train_next_tree(self, features_for_tree, X_train, y_g_h_train, index):
        self.dec_tree_list.append(StructureDecisionTreeMulti(
                        feature_configs=self.feature_configs,
                        feature_graphs=self.feature_graphs,
                        num_classes=self.num_classes[index],
                        min_size_split=self.min_size_split,
                        gamma=self.gamma * getattr(self, "reg_scale_", 1.0),
                        max_depth=self.max_depth,
                        reg_lambda=self.reg_lambda * getattr(self, "reg_scale_", 1.0),
                        feat_sample_by_node=self.feat_sample_by_node))
        self.dec_tree_list[index].fit(X_train, y_g_h_train,
                                  feature_sublist=features_for_tree,
                                  uv_dict=self.unique_vals_dict)

    def get_tensors_for_predict(self):
        if self.optimizable:
            cat_size = np.max(np.array([dt.get_max_split_size() for dt in self.dec_tree_list]))
            num_dt = len(self.dec_tree_list)
            max_nodes = np.max(np.array([dt.num_nodes for dt in self.dec_tree_list]))
            max_num_classes = np.max(self.num_classes)
            self.pred_tens_int = np.zeros((num_dt, max_nodes, cat_size+6), dtype=np.int32)-1
            self.pred_tens_float = np.zeros((num_dt, max_nodes, max_num_classes+2))
            for i in range(num_dt):
                self.convert_dt_to_matrix(i)
            self.optimized=True
        else:
            print("Model not optimizable for predict due to string or voronoi variable.")

    def fit(self, X_train, y_train, eval_set=None, eval_freq=10,
        early_stop_past_steps=1, choose_best_eval=True, 
        refit_train_val=False, 
        n_jobs=1, verbose=1):
        """Fit the prob regressor given training features and target values.

        Parameters
        ----------

        X_train : DataFrame
            A dataframe containing the features.  StructureBoost uses the
            column names rather than position to locate the features.  The
            set of features is determined by the feature_configs *not* 
            X_train.  Consequently, it is OK to pass in extra columns that
            are not used by the `feature_configs`.

        y_train : Series or numpy array
            The numerical target values.  Must have length the same size as
            the number of rows in X_train. 

        eval_set : tuple or list
            A tuple or list contaning the X values as the first element and
            y values of the second element.  Will output the model's loss
            function at each interval as specified by eval_freq.

        eval_freq : int, default is 10
            the number of steps between successive outputs of the
            loss fn value of the current model.  Each set of eval_freq number
            of trees is considered a "step" for `early_stop_past_steps`

        early_stop_past_steps : int, default is 0
            How far back to look to determine early stopping. Default is 0,
            which means it will stop immediately if the loss increases on the
            eval set. If set at m, it will stop if it has been m steps since
            the last "new low" was achieved. If set to -1, will deactivate
            early stopping. (Note that a "step" here means `eval_freq` number
            of trees). Larger numbers give more room for allowing temporary
            increases in the loss before giving up and stopping.

        choose_best_eval : bool, default is True
            When using early stopping, this determines whether or not to
            revisit the previous "step" evaluations and choose the best model.

        refit_train_val : bool, default is False
            When training with an eval_set and early stopping, this will run
            two passes of training.  The first will calculate the optimal
            number of trees for each forest using early stopping on the
            eval_set. The second pass will refit on the combined training and
            validation (eval_set) data using the numbers of trees calculated
            in the first step
"""
        self.dec_tree_list = []
        self.num_classes = []
        self.reg_scale_ = self._get_reg_scale(y_train)
        self.analyze_y_train(y_train)
        if (self.range_extension=='quantile_frac') and (self.binpt_method!='fixed-rss'):
            q_left, q_right, mult_factor = self.range_ext_param
            q_range = (np.quantile(y_train, q_right) - np.quantile(y_train, q_left))
            self.ext_amount = mult_factor*q_range

        # Determine the binpt_vecs for all trees
        self.binpt_vec_list = []
        # bpvec = np.array([])
        ## Revisit this to catch errors and (corner) cases
        i = 0
        curr_res = 0
        # for i in range(lb):
        self.binpt_vec_final = np.array([])
        while (curr_res<(self.max_resolution - self.num_coarse_bins)) and (i<self.num_trees):
            ngm = (i % (self.binpt_growth_wait+1)) != 0 #grow only once every bgw+1 steps
            ngm = ngm and (i>=self.initial_growth_steps)
            curr_binpt_vec = self.get_bin_pts(y_train, self.random_seed+i, no_growth_mode=ngm)
            self.binpt_vec_list.append(curr_binpt_vec.copy())
            self.num_classes.append(len(curr_binpt_vec)-1)
            self.binpt_vec_final = np.unique(np.concatenate((self.binpt_vec_final, curr_binpt_vec)))
            curr_res = len(self.binpt_vec_final)-1
            i+=1
        # if self.binpt_method=='auto':
        #     self.binpt_vec_final = bpvec
        while (i<self.num_trees):
            curr_binpt_vec = self.get_bin_pts(y_train, self.random_seed+i, no_growth_mode=True)
            self.binpt_vec_list.append(curr_binpt_vec.copy())
            self.num_classes.append(len(curr_binpt_vec)-1)
            i+=1
        self.num_classes=np.array(self.num_classes, dtype=np.int32)

        self._valid_trees_applied = 0   # see _update_valid_answer
        super().fit(X_train, y_train, eval_set=eval_set, eval_freq=eval_freq,
            early_stop_past_steps=early_stop_past_steps, 
            choose_best_eval=choose_best_eval, verbose=verbose)


    def predict_distributions(self, X_test, num_trees_to_use=-1, same_col_pos=True):
        if (type(X_test)==np.ndarray):
            if self.optimizable:
                if self.optimized:
                    return(self._predict_dist_fast(X_test, num_trees_to_use))
                else:
                    self.get_tensors_for_predict()
                    return(self._predict_dist_fast(X_test, num_trees_to_use))
            else:
                # clunky.. make X_test into a pd.DataFrame with appr columns
                # but this would be an unusual situation
                inv_cti = {j:i for (i,j) in self.column_to_int_dict.items}
                col_list = [inv_cti[i] if i in inv_cti.keys() else '_X_'+str(i)
                            for i in X_test.shape[0]]
                return(self._predict_dist_py(pd.DataFrame(X_test, columns=col_list), num_trees_to_use))
        elif (type(X_test)==pd.DataFrame):
            if same_col_pos:
                if self.optimizable:
                    if not self.optimized:
                        self.get_tensors_for_predict()
                    return(self._predict_dist_fast(X_test.to_numpy(), num_trees_to_use))
                else:
                    return(self._predict_dist_py(X_test, num_trees_to_use))
            else:
                return(self._predict_dist_py(X_test, num_trees_to_use))

    def _predict_dist_fast(self, X_test, int num_trees_to_use=-1,eps=1e-16):

        if not self.optimized:
            if self.optimizable:
                self.get_tensors_for_predict()
            else:
                print('Fast predict not possible for this model type')
                return None

        cdef int i
        num_rows = X_test.shape[0]
        if num_trees_to_use == -1:
            num_trees_to_use = self.num_trees_for_prediction
        fine_binpts = self.get_fine_binpts(num_trees_to_use)
        if self.initial_model is None:
            init_pdf_fine = self.init_pdf.add_binpts(fine_binpts)
            init_logprobvec_fine = np.log(np.maximum(init_pdf_fine.probvec, eps))
        else:
            warnings.warn("Initial model not yet implented")
        # tree traversal and summing onto the fine grid in one pass
        out_mat = predict_fine_logits(
                        self.pred_tens_float[:num_trees_to_use,:,:],
                        self.pred_tens_int[:num_trees_to_use,:,:],
                        X_test, np.array(self.binpt_vec_list[:num_trees_to_use]),
                        fine_binpts, self.learning_rate)
        out_mat += init_logprobvec_fine
        probmat = self.softmax_mat(out_mat)
        return(PdfGroup(fine_binpts, probmat=probmat))

    def predict_proba(self, X_test, num_trees_to_use=-1, same_col_pos=True):
        """Returns a matrix of bin probabilities.

        This is equivalent to calling `predict_distributions` and then returning
        the associated `probmat` attribute.

        Parameters
        ----------

        X_test : DataFrame
            A dataframe containing the features.  StructureBoost uses the
            column names rather than position to locate the features.  The
            set of features is determined by the feature_configs only.
            Consequently, it is OK to pass in extra columns to X_test that
            are not used by the particular model.

        num_trees_to_use: int, default is -1
            By default, model will use the "num_trees_for_prediction"
            attribute to determine how many trees to use.  However,
            you can specify to use only the first k trees by setting
            num_trees_to_use to the value k.  This is useful for understanding
            model performance as a function of model_size.

        same_col_ps: boolean, default is True
            This should only be set to False if you are unsure whether the
            columns of X_test are in the same position as they were during
            training time and you wish for the predict call to index by name.
            It will result in a slower prediction speed.

        Returns
        -------

        out_mat : array-like
            Returns a numpy array shape n x m, where n is the number of rows
            in X-test and m is the final number of bins in the PdfGroup.
        """
        return(self.predict_distributions(X_test, num_trees_to_use, same_col_pos).probmat)

    def get_fine_binpts(self, num_trees_to_use):
        fbp = np.concatenate([self.binpt_vec_list[i] 
                                    for i in range(num_trees_to_use)])
        fbp = np.unique(np.concatenate((fbp, self.initial_pred.binvec)))
        return(fbp)

    def get_pts_to_sample(self, y_train, no_growth_mode=False):
        if no_growth_mode:
            pts_to_sample = np.setdiff1d(np.array(self.binpt_vec_final), 
                                        [self.y_min_train,self.y_max_train,
                                        np.min(self.binpt_vec_final), np.max(self.binpt_vec_final)])

        elif self.binpt_method=='fixed-rss':
            pts_to_sample =  np.setdiff1d(np.array(self.binpt_vec), 
                                            [self.y_min_train,self.y_max_train,
                                            np.min(self.binpt_vec), np.max(self.binpt_vec)])
        elif self.binpt_method=='auto':
            num_sample_pts = self.num_coarse_bins-2 + 2*(self.range_extension=='none')
            if num_sample_pts>(self.num_uv-2):
                warnings.warn('Not enough unique values in y_train for num_coarse_bins')
            pts_to_sample = np.unique(np.quantile(y_train, np.random.uniform(size=num_sample_pts*2+10)))
            pts_to_sample = np.setdiff1d(pts_to_sample,[self.y_min_train,self.y_max_train])
            # With a discrete target the random quantiles can repeat, leaving
            # fewer distinct points than num_sample_pts: top up from the
            # unused unique values of y (without replacement).
            newpt_cands = np.setdiff1d(self.unique_y, np.union1d(
                        pts_to_sample,[self.y_min_train,self.y_max_train]))
            excess = len(pts_to_sample)-num_sample_pts
            if (excess>0) and (len(newpt_cands)>0):
                # Long-standing behavior when there are already enough
                # points: add `excess` more, so that existing models
                # reproduce.
                newpts = np.random.choice(newpt_cands, excess)
                pts_to_sample = np.union1d(pts_to_sample, newpts)
            elif excess<0:
                num_new = min(-excess, len(newpt_cands))
                if num_new>0:
                    newpts = np.random.choice(newpt_cands, num_new, replace=False)
                    pts_to_sample = np.union1d(pts_to_sample, newpts)
        return(pts_to_sample)

    def get_bin_pts(self, y_train, random_seed=None, no_growth_mode=False):
        if random_seed is not None:
            np.random.seed(random_seed)
        if self.binpt_method == 'fixed':
            return(self.binpt_vec) # should I return a copy here?
        elif self.binpt_method == 'atomic':
            return(self._atomic_bin_pts(y_train, no_growth_mode))
        else:
            pts_to_sample = self.get_pts_to_sample(y_train, no_growth_mode)
            num_sample_pts = self.num_coarse_bins-2 + 2*(self.range_extension=='none')
            num_avail = len(pts_to_sample)
            if num_sample_pts<=num_avail:
                # sampled_pts stays in random order (not sorted).  The
                # no-growth and fixed-rss branches drop sampled_pts[0], which
                # must be a random point so that every candidate can be used.
                # The 'midpt' and 'runif' rules therefore interpolate between
                # random pairs of points, which spreads the edges over the
                # range; sorting first was tried (PR #35) and was better on
                # some datasets and worse on others, so the order is kept.
                sampled_pts = np.random.choice(pts_to_sample, replace=False, size=num_sample_pts)
            else:
                raise ValueError(
                    f'num_coarse_bins={self.num_coarse_bins} needs '
                    f'{num_sample_pts} distinct interior bin points, but only '
                    f'{num_avail} are available (y_train has {self.num_uv} '
                    f'unique values).  Use fewer coarse bins, or '
                    f"binpt_method='fixed' or 'fixed-rss' for a discrete target.")
            if no_growth_mode:
                binvec = np.unique(
                            np.concatenate(([self.y_min_train],sampled_pts[1:], 
                                            [self.y_max_train])
                                          ))
            elif self.binpt_method=='fixed-rss':
                binvec = np.unique(
                            np.concatenate(([np.min(self.binpt_vec)],sampled_pts[1:], 
                                            [np.max(self.binpt_vec)])
                                          )) 

            elif (self.bin_interp == 'midpt'):
                binvec = np.unique(
                            np.concatenate(([self.y_min_train],(sampled_pts[1:]+sampled_pts[:-1])/2, 
                                            [self.y_max_train])
                                          ))
            elif (self.bin_interp == 'runif'):
                binvec = np.unique(
                            np.concatenate(([self.y_min_train], 
                                         sampled_pts[:-1]+(sampled_pts[1:]-sampled_pts[:-1])*
                                         np.random.uniform(size=len(sampled_pts)-1), 
                                         [self.y_max_train])
                                          ))
            if (self.range_extension=='quantile_frac') and (self.binpt_method!='fixed-rss'):
                added_pts = [self.y_min_train - self.ext_amount, self.y_max_train+self.ext_amount]
                binvec = np.unique(np.concatenate((added_pts, binvec)))
            if len(binvec)!=(self.num_coarse_bins+1):
                warnings.warn("wrong number of bins in random creation of intervals")
        return(binvec)

    def convert_dt_to_matrix(self, dt_num):
        curr_node = self.dec_tree_list[dt_num].dec_tree
        self.convert_subtree(curr_node, dt_num)

    def convert_subtree(self, node, dt_num):
        ni = node['node_index']
        if node['node_type']=='leaf':
            self.pred_tens_int[dt_num, ni, 0]= 0
            self.pred_tens_float[dt_num, ni, 1] = float(node['num_data_points'])
            self.pred_tens_float[dt_num, ni, 2:self.num_classes[dt_num]+2] = node['node_summary_val']
        else:
            self.pred_tens_float[dt_num, ni, 1] = float(node['num_data_points'])
            if node['feature_type']=='numerical':
                self.pred_tens_float[dt_num, ni, 0] = node['split_val']
                self.pred_tens_int[dt_num, ni, 0]= 1
            elif node['feature_type']=='categorical_int':
                setlen = len(node['left_split'])
                self.pred_tens_int[dt_num, ni, 6:6+setlen] = np.fromiter(node['left_split'], int, setlen)
                self.pred_tens_int[dt_num, ni, 0]= 2
                self.pred_tens_int[dt_num, ni, 5]= setlen
            self.pred_tens_int[dt_num, ni, 1]=self.column_to_int_dict[node['split_feature']]
            self.pred_tens_int[dt_num, ni, 2]=node['left_child']['node_index']
            self.pred_tens_int[dt_num, ni, 3]=node['right_child']['node_index']
            self.pred_tens_int[dt_num, ni, 4]=node['na_left']
            self.convert_subtree(node['left_child'], dt_num)
            self.convert_subtree(node['right_child'], dt_num)


def manage_zeros(probvec):
    mpv = np.clip(probvec, 1e-16, 1-1e-16)
    mpv = mpv/np.sum(mpv)
    return(mpv)

def manage_zeros2(probvec):
    mpv = np.minimum(probvec, 1e-16)
    # mpv = mpv/np.sum(mpv)
    return(mpv)

def get_result_tensor(binvec_list, fine_binvec, coarse_result_tens):
    num_fine_int = len(fine_binvec)-1
    num_rows, num_trees = coarse_result_tens.shape[:2]
    fine_result_tens = np.zeros((num_rows, num_trees, num_fine_int))
    for i in range(num_trees):
        fine_result_tens[:,i,:] = expand_result_mat(binvec_list[i], fine_binvec,
                                                   len(binvec_list[i])-1, num_fine_int, num_rows,
                                                   coarse_result_tens[:,i,:], fine_result_tens[:,i,:])
    return fine_result_tens

@cython.boundscheck(False)
@cython.wraparound(False)
def expand_result_mat(np.ndarray[double] coarse_interval_pts,
                      np.ndarray[double] fine_interval_pts, 
                      long num_coarse_int, long num_fine_int, long num_rows,
                      np.ndarray[double, ndim=2] coarse_results,
                      np.ndarray[double, ndim=2] fine_results):
    # Assume that all the coarse interval pts are in fine interval pts
    cdef long coarse_ptr=0, fine_ptr=0 #we assume the first pts are equal in both int pts
    cdef long row_ptr=0

    while ((coarse_ptr+1)<=num_coarse_int):
        while (fine_ptr<num_fine_int) and (fine_interval_pts[fine_ptr+1] <= coarse_interval_pts[coarse_ptr+1]):
            for row_ptr in range(num_rows):
                fine_results[row_ptr,fine_ptr] = coarse_results[row_ptr,coarse_ptr]
            fine_ptr+=1
        coarse_ptr+=1
    return(fine_results)

@cython.boundscheck(False)
@cython.wraparound(False)
def predict_with_tensor_c_mc(np.ndarray[double, ndim=3] dtm_float,
                      np.ndarray[np.int32_t, ndim=3] dtm,
                      np.ndarray[double, ndim=2] feat_array,
                      np.ndarray[np.int32_t] num_classes_arr):
    """This is the same as the structure_gb_multi version except for num_classes.

    Specifically, this permits that different trees may have a different 
    number of classes."""
    cdef long cat_vals_end
    cdef long max_num_classes = np.max(num_classes_arr)
    cdef long num_classes
    cdef np.ndarray[double, ndim=3] res_tens = np.zeros((
                                feat_array.shape[0], dtm.shape[0], max_num_classes))
    cdef long cn, ri, ind, j, k, q
    cdef double curr_val, ind_doub
    cdef bint at_leaf, found_val
    cdef np.ndarray[np.int32_t, ndim=2] isnan_array = np.isnan(feat_array).astype(np.int32)
    
    # These are in dtm_float
    cdef long THRESH = 0
    cdef long NODE_WEIGHT = 1
    cdef long NODE_VALUE_START = 2

    # These are in dtm_int
    cdef long NODE_TYPE = 0
    cdef long FEATURE_COL = 1
    cdef long LEFT_CHILD = 2
    cdef long RIGHT_CHILD = 3
    cdef long NA_LEFT = 4
    cdef long NUM_CAT_VALS = 5
    cdef long CAT_VALS_START = 6
    # categorical values for left: 6 ... whatever

    # meanings of values for NODE_TYPE in dtm_int
    cdef long LEAF = 0
    cdef long NUMER = 1
    cdef long CATEG = 2

    for k in range(dtm.shape[0]):
        num_classes=num_classes_arr[k]
        for ri in range(feat_array.shape[0]):
            cn = 0
            at_leaf = 0
            while not at_leaf:
                cn = int(cn)
                if dtm[k,cn, NODE_TYPE]==LEAF:
                    at_leaf = 1
                    for q in range(num_classes):
                        res_tens[ri,k,q] = dtm_float[k,cn,NODE_VALUE_START+q]
                elif dtm[k,cn, NODE_TYPE]==NUMER:
                    ind = dtm[k,cn, FEATURE_COL]
                    if isnan_array[ri,ind]:
                        cn = dtm[k,cn, LEFT_CHILD] if dtm[k,cn, NA_LEFT] else dtm[k,cn, RIGHT_CHILD]
                    else:
                        curr_val = feat_array[ri,ind]
                        cn = dtm[k,cn, LEFT_CHILD] if curr_val<dtm_float[k,cn, THRESH] else dtm[k,cn, RIGHT_CHILD]
                elif dtm[k,cn, NODE_TYPE]==CATEG:
                    curr_val = feat_array[ri,dtm[k,cn, FEATURE_COL]]
                    found_val = 0
                    j = CAT_VALS_START
                    cat_vals_end = CAT_VALS_START + dtm[k, cn, NUM_CAT_VALS]
                    while ((not found_val) & (j<cat_vals_end)):
                        if curr_val==dtm[k,cn, j]:
                            found_val=1
                        else:
                            j+=1
                    cn = dtm[k,cn, LEFT_CHILD] if found_val else dtm[k,cn, RIGHT_CHILD]
    return(res_tens)

def apply_tree_updates(logprob_old, old_binvec, delta_list, binvec_list,
                       double lr, double eps=1e-16, num_threads=1):
    """Apply one or more trees' coarse-bin updates to log-probabilities.

    Parameters
    ----------
    logprob_old : array, shape (n, F_old)
        Log-probability of each bin of ``old_binvec``, for each row (may be
        -inf for empty bins).
    old_binvec : array, shape (F_old + 1,)
        Increasing bin edges of the current distributions.
    delta_list : list of arrays, each shape (n, m_t)
        Each tree's update for each row, one value per coarse bin.
    binvec_list : list of arrays, each shape (m_t + 1,)
        Each tree's coarse bin edges.
    lr : float
        Learning rate; each update is multiplied by it.
    eps : float
        Floor on a bin's probability before the update is added, as in
        ``update_densities_to_logprobs``.
    num_threads : int, default 1
        Number of threads; rows are split into this many contiguous blocks.

    Returns
    -------
    new_binvec : array, shape (F + 1,)
        The union of all the bin edges.
    logprob : array, shape (n, F)
        Normalized log-probabilities on ``new_binvec``.
    prob : array, shape (n, F)
        The same, as probabilities.

    With a single tree this matches ``update_densities_to_logprobs``
    followed by a softmax: an old bin's probability is split over the new
    bins inside it in proportion to their widths, floored at ``eps``, and
    ``lr`` times the update of the coarse bin containing each new bin is
    added to its log.  Applying several trees at once adds their updates
    together before renormalizing, which gives the same distributions as
    applying them one at a time, unless a bin's probability falls below
    ``eps`` in between.
    """
    old_binvec = np.ascontiguousarray(old_binvec, dtype=np.float64)
    lp_old = np.ascontiguousarray(logprob_old, dtype=np.float64)
    num_trees = len(delta_list)
    if len(binvec_list) != num_trees:
        raise ValueError("delta_list and binvec_list must have the same length")
    new_binvec = old_binvec
    for bv in binvec_list:
        new_binvec = np.union1d(new_binvec, bv)
    num_new = len(new_binvec) - 1
    left = new_binvec[:-1]
    old_widths = np.diff(old_binvec)
    old_ind = np.clip(np.searchsorted(old_binvec, left, side='right') - 1,
                      0, len(old_binvec) - 2).astype(np.intp)
    with np.errstate(divide='ignore'):
        log_frac = np.log(np.diff(new_binvec) / old_widths[old_ind])
    # each tree's coarse bin for every new bin, as a column of the stacked
    # update matrix
    col_ind = np.empty((num_trees, num_new), dtype=np.intp)
    offset = 0
    for t in range(num_trees):
        bv = np.asarray(binvec_list[t], dtype=np.float64)
        m_t = len(bv) - 1
        col_ind[t] = offset + np.clip(
            np.searchsorted(bv, left, side='right') - 1, 0, m_t - 1)
        offset += np.asarray(delta_list[t]).shape[1]
    deltas = np.ascontiguousarray(
        np.hstack([np.asarray(d, dtype=np.float64) for d in delta_list])
        if num_trees else np.zeros((lp_old.shape[0], 0)))
    if deltas.shape[0] != lp_old.shape[0]:
        raise ValueError("each update must have one row per distribution")
    logprob = np.empty((lp_old.shape[0], num_new))
    prob = np.empty((lp_old.shape[0], num_new))
    cdef const double[:, ::1] lp_v = lp_old
    cdef const Py_ssize_t[::1] oi_v = old_ind
    cdef const double[::1] lf_v = log_frac
    cdef const Py_ssize_t[:, ::1] ci_v = col_ind
    cdef const double[:, ::1] d_v = deltas
    cdef double[:, ::1] logprob_v = logprob
    cdef double[:, ::1] prob_v = prob
    cdef double log_eps = np.log(eps)

    def work(Py_ssize_t r0, Py_ssize_t r1):
        with nogil:
            _apply_tree_updates(lp_v, oi_v, lf_v, ci_v, d_v, lr, log_eps,
                                logprob_v, prob_v, r0, r1)
    run_row_blocks(lp_old.shape[0], num_threads, work)
    return new_binvec, logprob, prob


def coarse_bin_probs(probmat, fine_binvec, coarse_binvec, double eps=1e-16,
                     num_threads=1):
    """Probability of each coarse bin, from probabilities on fine bins.

    Each fine bin's probability is spread uniformly over it.  Gives the same
    result as ``PdfGroup(fine_binvec, probmat).bins_to_probs(coarse_binvec)``
    (up to rounding), including its handling of a fine support wider than
    the coarse range: probability below the first coarse edge counts towards
    the first coarse bin and probability above the last edge is dropped
    before renormalizing.  Each coarse probability is floored at ``eps``.

    Parameters
    ----------
    probmat : array, shape (n, F)
    fine_binvec : array, shape (F + 1,), strictly increasing
    coarse_binvec : array, shape (m + 1,), strictly increasing
    eps : float
    num_threads : int, default 1
        Number of threads; rows are split into this many contiguous blocks.

    Returns
    -------
    array, shape (n, m)
    """
    fine = np.ascontiguousarray(fine_binvec, dtype=np.float64)
    coarse = np.ascontiguousarray(coarse_binvec, dtype=np.float64)
    P = np.ascontiguousarray(probmat, dtype=np.float64)
    if P.ndim != 2 or P.shape[1] != len(fine) - 1:
        raise ValueError(f"probmat must have {len(fine) - 1} columns")
    m = len(coarse) - 1
    merged = np.union1d(fine, coarse)
    left, right = merged[:-1], merged[1:]
    inside = (left >= fine[0]) & (right <= fine[-1]) & (left < coarse[-1])
    fine_ind = np.clip(np.searchsorted(fine, left, side='right') - 1,
                       0, len(fine) - 2)
    frac = np.where(inside, (right - left) / np.diff(fine)[fine_ind], 0.0)
    coarse_ind = np.clip(np.searchsorted(coarse, left, side='right') - 1,
                         0, m - 1)
    keep = frac > 0
    cdef const Py_ssize_t[::1] fi = np.ascontiguousarray(fine_ind[keep], dtype=np.intp)
    cdef const double[::1] fr = np.ascontiguousarray(frac[keep])
    cdef const Py_ssize_t[::1] ci = np.ascontiguousarray(coarse_ind[keep], dtype=np.intp)
    cdef const double[:, ::1] Pv = P
    out = np.zeros((P.shape[0], m))
    cdef double[:, ::1] out_v = out

    def work(Py_ssize_t r0, Py_ssize_t r1):
        with nogil:
            _coarse_bin_probs(Pv, fi, fr, ci, eps, out_v, r0, r1)
    run_row_blocks(P.shape[0], num_threads, work)
    return out


@cython.boundscheck(False)
@cython.wraparound(False)
@cython.cdivision(True)
cdef void _coarse_bin_probs(const double[:, ::1] P,
                            const Py_ssize_t[::1] fine_ind,
                            const double[::1] frac,
                            const Py_ssize_t[::1] coarse_ind,
                            double eps, double[:, ::1] out,
                            Py_ssize_t r0, Py_ssize_t r1) noexcept nogil:
    # rows r0..r1-1 of out (zero on entry)
    cdef Py_ssize_t K = frac.shape[0]
    cdef Py_ssize_t m = out.shape[1]
    cdef Py_ssize_t r, k, i
    cdef double tot, inv
    for r in range(r0, r1):
        for k in range(K):
            out[r, coarse_ind[k]] += P[r, fine_ind[k]] * frac[k]
        tot = 0
        for i in range(m):
            if out[r, i] < eps:
                out[r, i] = eps
            tot += out[r, i]
        inv = 1.0 / tot
        for i in range(m):
            out[r, i] *= inv


@cython.boundscheck(False)
@cython.wraparound(False)
@cython.cdivision(True)
cdef void _apply_tree_updates(const double[:, ::1] lp_old,
                              const Py_ssize_t[::1] old_ind,
                              const double[::1] log_frac,
                              const Py_ssize_t[:, ::1] col_ind,
                              const double[:, ::1] deltas,
                              double lr, double log_eps,
                              double[:, ::1] logprob,
                              double[:, ::1] prob,
                              Py_ssize_t r0, Py_ssize_t r1) noexcept nogil:
    # rows r0..r1-1
    cdef Py_ssize_t num_new = old_ind.shape[0]
    cdef Py_ssize_t num_trees = col_ind.shape[0]
    cdef Py_ssize_t r, f, t
    cdef double v, mx, tot, lse, inv
    for r in range(r0, r1):
        mx = -INFINITY
        for f in range(num_new):
            v = lp_old[r, old_ind[f]] + log_frac[f]
            if v < log_eps:
                v = log_eps
            for t in range(num_trees):
                v += lr * deltas[r, col_ind[t, f]]
            logprob[r, f] = v
            if v > mx:
                mx = v
        tot = 0
        for f in range(num_new):
            v = exp(logprob[r, f] - mx)
            prob[r, f] = v
            tot += v
        inv = 1.0 / tot
        lse = mx + log(tot)
        for f in range(num_new):
            prob[r, f] *= inv
            logprob[r, f] -= lse


@cython.boundscheck(False)  # Deactivate bounds checking
@cython.wraparound(False)   # Deactivate negative indexing.
def update_densities_to_logprobs(np.ndarray[double, ndim=2] densitymat, 
                               np.ndarray[double] density_binpts, 
                               np.ndarray[double, ndim=2] deltamat, 
                               np.ndarray[double] delta_binpts,
                               np.ndarray[double] fine_binpts,
                               np.ndarray[double] fine_bin_widths,
                               double lr):
    cdef long num_rows = densitymat.shape[0]
    cdef long num_fine_bins = len(fine_binpts)-1
    cdef double eps=1e-16
    cdef long dens_ptr =0
    cdef long delta_ptr = 0
    cdef long row_ptr, fine_ptr
    cdef double fine_prob, fbw, curr_delta
    cdef np.ndarray[double, ndim=2] fine_logprobmat = np.zeros((num_rows, num_fine_bins))
    
    for fine_ptr in range(num_fine_bins):
        fbw = fine_bin_widths[fine_ptr]
        for row_ptr in range(num_rows):
            fine_prob = fbw*densitymat[row_ptr, dens_ptr]
            curr_delta = deltamat[row_ptr,delta_ptr]
            if fine_prob<eps:
                fine_prob=eps
            fine_logprobmat[row_ptr, fine_ptr] = clog(fine_prob) + lr*curr_delta
        if fine_binpts[fine_ptr+1] >= density_binpts[dens_ptr+1]:
            dens_ptr+=1
        if fine_binpts[fine_ptr+1] >= delta_binpts[delta_ptr+1]:
            delta_ptr+=1
    return(fine_logprobmat)

def tensor_result_sum_fine(coarse_pred, bv_mat, fine_binpts, double lr):
    """Sums the trees' coarse-bin predictions onto the fine grid.

    For each row r and fine bin f, returns
    ``lr * sum_i coarse_pred[r, i, c_i(f)]``, where c_i(f) is the coarse bin
    of tree i (bin edges ``bv_mat[i]``) that contains fine bin f. The fine
    grid ``fine_binpts`` is expected to contain every tree's bin edges.
    Fine bins below a tree's first edge use its first bin; fine bins above
    its last edge use its last bin.

    Parameters
    ----------
    coarse_pred : array, shape (num_rows, num_trees, num_coarse_bins)
    bv_mat : array, shape (>= num_trees, num_coarse_bins + 1)
    fine_binpts : array, shape (num_fine_bins + 1,)
    lr : learning rate

    Returns
    -------
    array, shape (num_rows, num_fine_bins)
    """
    return _tensor_result_sum_fine(
        np.ascontiguousarray(coarse_pred, dtype=np.float64),
        np.ascontiguousarray(bv_mat, dtype=np.float64),
        np.ascontiguousarray(fine_binpts, dtype=np.float64), lr)


@cython.boundscheck(False)  # Deactivate bounds checking
@cython.wraparound(False)   # Deactivate negative indexing.
cdef _tensor_result_sum_fine(double[:, :, ::1] coarse_pred,
                             double[:, ::1] bv_mat,
                             double[::1] fine_binpts, double lr):
    # A tree's contribution is constant across all the fine bins inside one
    # of its coarse bins, so rather than re-adding every tree at every fine
    # bin (rows x trees x fine bins), keep a running sum per row and update
    # it only where some tree moves on to its next coarse bin
    # (rows x (fine bins + trees x coarse bins)). Rows are the outer loop so
    # each row's inputs and outputs are read and written contiguously.
    cdef Py_ssize_t num_rows = coarse_pred.shape[0]
    cdef Py_ssize_t nt = coarse_pred.shape[1]
    cdef Py_ssize_t num_cb = coarse_pred.shape[2]
    cdef Py_ssize_t num_fi = fine_binpts.shape[0] - 1
    cdef Py_ssize_t f, i, r, e, t, c
    cdef Py_ssize_t num_ev = 0
    cdef double s

    if bv_mat.shape[0] < nt:
        raise ValueError("bv_mat has fewer rows than coarse_pred has trees")

    out_np = np.zeros((num_rows, max(num_fi, 0)))
    cdef double[:, ::1] out = out_np
    if num_rows == 0 or num_fi <= 0 or nt == 0:
        return out_np

    # 1. Where each tree moves to its next coarse bin (independent of rows).
    ev_fine_np, ev_tree_np, ev_bin_np = _fine_grid_events(
        bv_mat, fine_binpts, nt, min(bv_mat.shape[1] - 1, num_cb) - 1)
    cdef Py_ssize_t[::1] ev_fine = ev_fine_np
    cdef Py_ssize_t[::1] ev_tree = ev_tree_np
    cdef Py_ssize_t[::1] ev_bin = ev_bin_np
    num_ev = ev_fine.shape[0]

    # 2. One pass per row, updating the running sum at each recorded change.
    with nogil:
        for r in range(num_rows):
            s = 0.0
            for i in range(nt):
                s += coarse_pred[r, i, 0]
            e = 0
            for f in range(num_fi):
                while e < num_ev and ev_fine[e] == f:
                    t = ev_tree[e]
                    c = ev_bin[e]
                    s += coarse_pred[r, t, c] - coarse_pred[r, t, c - 1]
                    e += 1
                out[r, f] = lr * s
    return out_np


@cython.boundscheck(False)
@cython.wraparound(False)
cdef _fine_grid_events(double[:, ::1] bv_mat, double[::1] fine_binpts,
                       Py_ssize_t nt, Py_ssize_t last_bin):
    """Where each tree moves on to its next coarse bin along the fine grid.

    Returns arrays (ev_fine, ev_tree, ev_bin), sorted by ev_fine: at fine
    bin ev_fine[e], tree ev_tree[e] moves from coarse bin ev_bin[e]-1 to
    ev_bin[e]. A tree is in coarse bin 0 at fine bin 0 and never moves past
    last_bin.
    """
    cdef Py_ssize_t num_fi = fine_binpts.shape[0] - 1
    cdef Py_ssize_t f, i, num_ev = 0
    cdef Py_ssize_t max_ev = nt * max(last_bin, 0)
    ev_fine_np = np.empty(max_ev, dtype=np.intp)
    ev_tree_np = np.empty(max_ev, dtype=np.intp)
    ev_bin_np = np.empty(max_ev, dtype=np.intp)
    cdef Py_ssize_t[::1] ev_fine = ev_fine_np
    cdef Py_ssize_t[::1] ev_tree = ev_tree_np
    cdef Py_ssize_t[::1] ev_bin = ev_bin_np
    cdef Py_ssize_t[::1] ptr = np.zeros(max(nt, 1), dtype=np.intp)
    with nogil:
        for f in range(num_fi - 1):
            for i in range(nt):
                if ptr[i] < last_bin and fine_binpts[f + 1] >= bv_mat[i, ptr[i] + 1]:
                    ptr[i] += 1
                    ev_fine[num_ev] = f + 1
                    ev_tree[num_ev] = i
                    ev_bin[num_ev] = ptr[i]
                    num_ev += 1
    return ev_fine_np[:num_ev], ev_tree_np[:num_ev], ev_bin_np[:num_ev]


# Node layout of the prediction tensors (see Coarsage.convert_subtree)
cdef enum:
    # pred_tens_float[tree, node, :]: threshold, node weight, leaf values...
    F_THRESH = 0
    F_VALUES_START = 2
    # pred_tens_int[tree, node, :]: node type, feature column, left child,
    # right child, NA goes left, number of left categories, left categories...
    I_NODE_TYPE = 0
    I_FEATURE_COL = 1
    I_LEFT_CHILD = 2
    I_RIGHT_CHILD = 3
    I_NA_LEFT = 4
    I_NUM_CAT_VALS = 5
    I_CAT_VALS_START = 6
    # node types
    NODE_LEAF = 0
    NODE_NUMER = 1
    NODE_CATEG = 2


def predict_fine_logits(pred_tens_float, pred_tens_int, X, bv_mat,
                        fine_binpts, double lr, Py_ssize_t chunk_size=4096):
    """Tree traversal and fine-grid sum in one pass.

    Equivalent to::

        coarse = predict_with_tensor_c_mc(pred_tens_float, pred_tens_int, X, num_classes)
        tensor_result_sum_fine(coarse, bv_mat, fine_binpts, lr)

    but never builds the (rows x trees x coarse bins) array of leaf values:
    each row's leaf in each tree is found and its values are summed onto the
    fine grid directly. Rows are processed in chunks of ``chunk_size``, so
    the only per-row storage besides the output is one leaf index per tree.

    Parameters
    ----------
    pred_tens_float, pred_tens_int : prediction tensors for the trees to
        use (shape (num_trees, max_nodes, ...)), as built by
        Coarsage.get_tensors_for_predict
    X : array, shape (num_rows, num_features)
    bv_mat : array, shape (>= num_trees, num_coarse_bins + 1)
    fine_binpts : array, shape (num_fine_bins + 1,)
    lr : learning rate

    Returns
    -------
    array, shape (num_rows, num_fine_bins)
    """
    cdef double[:, :, ::1] dtm_float = np.ascontiguousarray(pred_tens_float, dtype=np.float64)
    cdef np.int32_t[:, :, ::1] dtm_int = np.ascontiguousarray(pred_tens_int, dtype=np.int32)
    # const: X may be read-only (pandas 3 returns read-only views from
    # to_numpy, and np.ascontiguousarray passes those through uncopied)
    cdef const double[:, ::1] feats = np.ascontiguousarray(X, dtype=np.float64)
    cdef double[:, ::1] bv = np.ascontiguousarray(bv_mat, dtype=np.float64)
    cdef double[::1] fine = np.ascontiguousarray(fine_binpts, dtype=np.float64)

    cdef Py_ssize_t nt = dtm_int.shape[0]
    cdef Py_ssize_t num_rows = feats.shape[0]
    cdef Py_ssize_t num_fi = fine.shape[0] - 1
    if bv.shape[0] < nt:
        raise ValueError("bv_mat has fewer rows than there are trees")
    if dtm_float.shape[0] != nt or dtm_float.shape[1] != dtm_int.shape[1]:
        raise ValueError("pred_tens_float and pred_tens_int do not match")
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")

    out_np = np.zeros((num_rows, max(num_fi, 0)))
    if num_rows == 0 or num_fi <= 0 or nt == 0:
        return out_np
    cdef double[:, ::1] out = out_np

    # a tree's coarse bins are its leaf-value slots; never go past either
    ev_fine_np, ev_tree_np, ev_bin_np = _fine_grid_events(
        bv, fine, nt, min(bv.shape[1] - 1, dtm_float.shape[2] - F_VALUES_START) - 1)
    cdef Py_ssize_t[::1] ev_fine = ev_fine_np
    cdef Py_ssize_t[::1] ev_tree = ev_tree_np
    cdef Py_ssize_t[::1] ev_bin = ev_bin_np

    cdef np.int32_t[:, ::1] leaves = np.empty((min(chunk_size, num_rows), nt),
                                              dtype=np.int32)
    cdef Py_ssize_t start, end
    for start in range(0, num_rows, chunk_size):
        end = min(start + chunk_size, num_rows)
        with nogil:
            _find_leaves(dtm_float, dtm_int, feats, start, end, leaves)
            _sum_leaves_fine(dtm_float, leaves, start, end, ev_fine, ev_tree,
                             ev_bin, lr, out)
    return out_np


@cython.boundscheck(False)
@cython.wraparound(False)
cdef void _find_leaves(double[:, :, ::1] dtm_float,
                       np.int32_t[:, :, ::1] dtm_int,
                       const double[:, ::1] feats,
                       Py_ssize_t start, Py_ssize_t end,
                       np.int32_t[:, ::1] leaves) noexcept nogil:
    # Same traversal as predict_with_tensor_c_mc, but records the leaf's
    # node index instead of copying its values. Trees are the outer loop so
    # each tree's nodes stay in cache across the chunk's rows.
    cdef Py_ssize_t k, r, cn, j, cat_end
    cdef np.int32_t node_type
    cdef double val
    cdef bint found
    for k in range(dtm_int.shape[0]):
        for r in range(start, end):
            cn = 0
            while True:
                node_type = dtm_int[k, cn, I_NODE_TYPE]
                if node_type == NODE_NUMER:
                    val = feats[r, dtm_int[k, cn, I_FEATURE_COL]]
                    if val != val:   # NaN
                        cn = (dtm_int[k, cn, I_LEFT_CHILD] if dtm_int[k, cn, I_NA_LEFT]
                              else dtm_int[k, cn, I_RIGHT_CHILD])
                    elif val < dtm_float[k, cn, F_THRESH]:
                        cn = dtm_int[k, cn, I_LEFT_CHILD]
                    else:
                        cn = dtm_int[k, cn, I_RIGHT_CHILD]
                elif node_type == NODE_CATEG:
                    val = feats[r, dtm_int[k, cn, I_FEATURE_COL]]
                    found = 0
                    cat_end = I_CAT_VALS_START + dtm_int[k, cn, I_NUM_CAT_VALS]
                    for j in range(I_CAT_VALS_START, cat_end):
                        if val == dtm_int[k, cn, j]:
                            found = 1
                            break
                    cn = (dtm_int[k, cn, I_LEFT_CHILD] if found
                          else dtm_int[k, cn, I_RIGHT_CHILD])
                else:
                    # NODE_LEAF (any other value would mean a malformed
                    # tensor; stop rather than loop forever)
                    break
            leaves[r - start, k] = <np.int32_t>cn


@cython.boundscheck(False)
@cython.wraparound(False)
cdef void _sum_leaves_fine(double[:, :, ::1] dtm_float,
                           np.int32_t[:, ::1] leaves,
                           Py_ssize_t start, Py_ssize_t end,
                           Py_ssize_t[::1] ev_fine, Py_ssize_t[::1] ev_tree,
                           Py_ssize_t[::1] ev_bin, double lr,
                           double[:, ::1] out) noexcept nogil:
    # Running-sum version of tensor_result_sum_fine, reading each tree's
    # values straight from the row's leaf.
    cdef Py_ssize_t nt = leaves.shape[1]
    cdef Py_ssize_t num_fi = out.shape[1]
    cdef Py_ssize_t num_ev = ev_fine.shape[0]
    cdef Py_ssize_t r, i, f, e, t, c, lf
    cdef double s
    for r in range(start, end):
        s = 0.0
        for i in range(nt):
            s += dtm_float[i, leaves[r - start, i], F_VALUES_START]
        e = 0
        for f in range(num_fi):
            while e < num_ev and ev_fine[e] == f:
                t = ev_tree[e]
                c = ev_bin[e]
                lf = leaves[r - start, t]
                s += (dtm_float[t, lf, F_VALUES_START + c]
                      - dtm_float[t, lf, F_VALUES_START + c - 1])
                e += 1
            out[r, f] = lr * s

# @cython.boundscheck(False)  # Deactivate bounds checking
# @cython.wraparound(False)   # Deactivate negative indexing.
# def update_densities_to_logprobs_simple(np.ndarray[double, ndim=2] probmat, 
#                                np.ndarray[double] fine_binpts,
#                                np.ndarray[double, ndim=2] deltamat, 
#                                np.ndarray[double] delta_binpts,
#                                double lr):
    
#     cdef long num_rows = probmat.shape[0]
#     cdef long num_fine_bins = len(fine_binpts)-1
#     cdef double eps=1e-16
#     cdef long delta_ptr = 0
#     cdef long row_ptr, fine_ptr
#     cdef double fine_prob, curr_delta
#     cdef np.ndarray[double, ndim=2] fine_logprobmat = np.zeros((num_rows, num_fine_bins))
    
#     for fine_ptr in range(num_fine_bins):
#         for row_ptr in range(num_rows):
#             fine_prob = probmat[row_ptr, fine_ptr]
#             curr_delta = deltamat[row_ptr,delta_ptr]
#             if fine_prob<eps:
#                 fine_prob=eps
#             fine_logprobmat[row_ptr, fine_ptr] = clog(fine_prob) + lr*curr_delta
#         fine_ptr+=1
#         if fine_binpts[fine_ptr+1] >= delta_binpts[delta_ptr+1]:
#             delta_ptr+=1
#     return(fine_logprobmat)

