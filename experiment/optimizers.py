"""Budget-accounted searches; an objective invocation is one model fit, including initialization."""
import importlib.util
from importlib.metadata import distribution
import numpy as np
from search import optimize as lemming

NAMES = ['ALA', 'SSA', 'RIME', 'WOA', 'PSO', 'CPO']
LOWER = [.0001, 32, 32]
UPPER = [.01, 128, 128]

class EndOfBudget(Exception):
    pass

def run(method, objective, seed, budget=300):
    ledger = []
    def scored(v):
        if len(ledger) >= budget:
            raise EndOfBudget()
        v = np.asarray(v, dtype=float).copy()
        if not (np.isfinite(v).all() and (v >= LOWER).all() and (v <= UPPER).all()):
            raise ValueError(f'Out-of-bounds candidate: {v}')
        # Some implementations draw from NumPy's global RNG; training sets its own seed.
        state = np.random.get_state()
        try:
            cost = float(objective(v))
        finally:
            np.random.set_state(state)
        if not np.isfinite(cost):
            raise ValueError(f'Nonfinite objective: {cost}')
        ledger.append((v.copy(),cost))
        return cost
    generations = (budget + 9)//10 - 1
    try:
        if method == 'ALA':
            lemming(scored,seed,budget,'ALA')
        elif method == 'CPO':
            np.random.seed(seed)
            path = distribution('porcupy').locate_file('porcupy/cpo.py')
            spec = importlib.util.spec_from_file_location('cpo_algorithm',path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            module.cpo(scored,LOWER,UPPER,pop_size=10,max_iter=max(2,generations))
        else:
            from mealpy import FloatVar, Problem, RIME, WOA, PSO, SSA
            classes = {'RIME': RIME.OriginalRIME,'WOA': WOA.OriginalWOA,
                       'PSO': PSO.OriginalPSO,'SSA': SSA.OriginalSSA}
            problem = Problem(bounds=FloatVar(lb=LOWER,ub=UPPER,name='config'),
                              minmax='min',obj_func=scored,log_to=None)
            # Declare the known scalar objective; MEALPY otherwise spends a fit on shape detection.
            problem._n_objs, problem.obj_weights = 1, np.ones(1)
            classes[method](epoch=generations,pop_size=10).solve(problem,mode='single',seed=seed)
    except EndOfBudget:
        pass
    if len(ledger) != budget:
        raise RuntimeError(f'{method} used {len(ledger)} of {budget} evaluations')
    v, loss = min(ledger,key=lambda pair:pair[1])
    return dict(learning_rate=float(v[0]),dimension=int(np.rint(v[1])),width=int(np.rint(v[2])),
                best_validation_mse=loss,n_evaluations=len(ledger))
