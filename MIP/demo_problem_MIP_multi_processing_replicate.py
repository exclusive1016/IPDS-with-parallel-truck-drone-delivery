"""Revised IPDS benchmark. Python 3.11+, gurobipy for MIP runs.

Run from MIP/ (or any directory), e.g.:
  python demo_problem_MIP_multi_processing_replicate.py --file base_instances_P3.json --n 20
  python demo_problem_MIP_multi_processing_replicate.py --all
  python demo_problem_MIP_multi_processing_replicate.py --all --heuristic-only
All time limits are per instance; default 3600 s for n <= 20, 600 s otherwise.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import time
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from multiprocessing import Pool, freeze_support
from pathlib import Path

# Import Gurobi only in the MIP worker: heuristic-only runs need no license.
HERE = Path(__file__).resolve().parent
FILES = ('base_instances_P3.json', 'base_instances_P4.json',
         'correlated_instances_P4.json', 'time_ratio_instances_P3.json',
         'time_ratio_instances_P4.json', 'perturbed_instances_P4.json')
ALGORITHMS = ('Truck', 'MaxDrone', 'Proposed', 'SPT_OS', 'Ratio_OS')


# ==========================================
# 1. Instance data and O(n log n) FFD
# ==========================================
def integer_weights(w, W_t, W_d):
    """Exact integer representation of the stored decimal weights/capacities.
    Avoid rounding perturbed data to four decimal places, especially near Wt.
    """
    values = [Decimal(str(x)) for x in [*w, W_t, W_d]]
    digits = max(0, max(-x.as_tuple().exponent for x in values))
    scale = 10 ** digits
    ints = [int(x * scale) for x in values]
    return ints[:-2], ints[-2], ints[-1]


@dataclass
class Instance:
    data: dict

    def __post_init__(self):
        self.n = int(self.data['n'])
        self.p = list(map(float, self.data['p_j']))
        self.w = list(map(float, self.data['w_j']))
        self.W_t = float(self.data.get('Wt', 1.0))
        self.W_d = float(self.data['Wd'])
        self.T_t = float(self.data['T_t'])
        self.T_d = float(self.data['T_d'])
        self.problem = self.data['Problem']
        self.jobs = list(range(self.n))
        if not (self.n > 0 and len(self.p) == len(self.w) == self.n
                and all(math.isfinite(x) and x > 0 for x in self.p + self.w)
                and 0 < self.W_d <= self.W_t and 0 < self.T_d <= self.T_t
                and all(x <= self.W_t for x in self.w)):
            raise ValueError('Invalid instance parameters')
        self.w_int, self.Wt_int, self.Wd_int = integer_weights(self.w, self.W_t, self.W_d)
        self.heavy = [j for j in self.jobs if self.w_int[j] > self.Wd_int]
        self.eligible = [j for j in self.jobs if self.w_int[j] <= self.Wd_int]
        self.p_min = min((self.p[j] for j in self.eligible), default=math.inf)
        self.P = math.fsum(self.p)
        self.M = self.P + self.n * self.T_t


class FirstFitTree:
    """Leaves represent opened bins in creation order, storing residual capacity.
    Unopened leaves have value -1. Each internal node stores a maximum.
    """
    def __init__(self, n):
        self.size = 1 << (max(1, n) - 1).bit_length()
        self.tree = [-1] * (2 * self.size)

    def find(self, weight):
        if self.tree[1] < weight:
            return None
        node = 1
        while node < self.size:
            node *= 2
            if self.tree[node] < weight:
                node += 1
        return node - self.size

    def update(self, i, residual):
        node = self.size + i
        self.tree[node] = residual
        while node > 1:
            node //= 2
            self.tree[node] = max(self.tree[2 * node], self.tree[2 * node + 1])


def FFD_packing(jobs, inst):
    """Return batches of job IDs. Ties are broken by original job index."""
    if not jobs:
        return []
    tree = FirstFitTree(len(jobs))
    batches, residuals = [], []
    for j in sorted(jobs, key=lambda j: (-inst.w_int[j], j)):
        weight = inst.w_int[j]
        i = tree.find(weight)
        if i is None:
            i = len(batches)
            batches.append([j])
            residuals.append(inst.Wt_int - weight)
        else:
            batches[i].append(j)
            residuals[i] -= weight
        tree.update(i, residuals[i])
    return batches


# ==========================================
# 2. Procedure OS and approximation algorithms
# ==========================================
@dataclass
class Schedule:
    makespan: float
    # Each task is (vehicle, tuple of job IDs), in production order.
    tasks: list


def sorted_tasks(truck_batches, drone_jobs, inst):
    tb = sorted((tuple(b) for b in truck_batches),
                key=lambda b: math.fsum(inst.p[j] for j in b))
    dj = sorted(drone_jobs, key=lambda j: (inst.p[j], j))
    return tb, dj


def Procedure_OS(truck_batches, drone_jobs, inst):
    tb, dj = sorted_tasks(truck_batches, drone_jobs, inst)
    tasks = [(('t', b), math.fsum(inst.p[j] for j in b), (len(tb)-i)*inst.T_t)
             for i, b in enumerate(tb)]
    tasks += [(('d', (j,)), inst.p[j], (len(dj)-i)*inst.T_d)
              for i, j in enumerate(dj)]
    tasks.sort(key=lambda t: -t[2])  # stable; truck first for equal cross-vehicle tails
    C, D = 0.0, 0.0
    for _, P, q in tasks:
        C += P
        D = max(D, C + q)
    return Schedule(D, [task for task, _, _ in tasks])


def dispatch_schedule(tasks, inst):
    """Decode actual production completion, truck/drone dispatch and return times."""
    C, St, Sd = [0.0]*inst.n, [0.0]*inst.n, [0.0]*inst.n
    order, batches, drone_jobs = [], [], []
    clock = truck_return = drone_return = 0.0
    for vehicle, group in tasks:
        for j in group:
            order.append(j)
            clock += inst.p[j]
            C[j] = clock
        if vehicle == 't':
            i = len(batches)
            batches.append(group)
            St[i] = max(clock, truck_return)
            truck_return = St[i] + inst.T_t
        else:
            if len(group) != 1:
                raise ValueError('Drone task must contain exactly one job')
            j = group[0]
            drone_jobs.append(j)
            Sd[j] = max(clock, drone_return)
            drone_return = Sd[j] + inst.T_d
    return dict(C=C, St=St, Sd=Sd, order=order, batches=batches,
                drone_jobs=drone_jobs, D_max=max(truck_return, drone_return))


def Algorithm_FFD_Drone_Last(inst):
    tb, dj = sorted_tasks(FFD_packing(inst.heavy, inst), inst.eligible, inst)
    tasks = [('t', b) for b in tb] + [('d', (j,)) for j in dj]
    return Schedule(dispatch_schedule(tasks, inst)['D_max'], tasks)


def Algorithm_Proposed_OS(inst, rule='weight'):
    """Enumerate ALL l = 0,...,n'. FFD+OS with different assignment orders.
    weight: descending w_j; SPT: ascending p_j; ratio: ascending p_j/w_j.
    """
    if rule == 'weight':
        key = lambda j: (-inst.w_int[j], j)
    elif rule == 'SPT':
        key = lambda j: (inst.p[j], j)
    elif rule == 'ratio':
        # Fractions avoid accidental floating-point tie changes in p_j/w_j.
        key = lambda j: (Fraction(str(inst.p[j])) / inst.w_int[j], j)
    else:
        raise ValueError(rule)
    candidates = sorted(inst.eligible, key=key)
    best = None
    for l in range(len(candidates) + 1):
        drone_jobs = candidates[:l]
        truck_jobs = inst.heavy + candidates[l:]
        schedule = Procedure_OS(FFD_packing(truck_jobs, inst), drone_jobs, inst)
        if best is None or schedule.makespan < best.makespan:
            best = schedule
    return best


def Baseline_Truck_Only(inst):
    return Procedure_OS(FFD_packing(inst.jobs, inst), [], inst)


def Baseline_Max_Drone(inst):
    return Procedure_OS(FFD_packing(inst.heavy, inst), inst.eligible, inst)


def Proposed_Algorithm(inst):
    if inst.p_min >= inst.T_d:
        return 'FFD+Drone Last', Algorithm_FFD_Drone_Last(inst)
    return 'FFD+OS', Algorithm_Proposed_OS(inst)


def evaluate_heuristics(inst):
    """Calculate the proposed algorithm once, then reuse its schedule as MIP start."""
    schedules, times = {}, {}
    begin = time.process_time()
    algorithm, schedules['Proposed'] = Proposed_Algorithm(inst)
    times['Proposed'] = time.process_time() - begin
    rules = {'Truck': Baseline_Truck_Only, 'MaxDrone': Baseline_Max_Drone}
    if inst.problem == 'P4':
        rules.update(SPT_OS=lambda inst: Algorithm_Proposed_OS(inst, 'SPT'),
                     Ratio_OS=lambda inst: Algorithm_Proposed_OS(inst, 'ratio'))
    for name, solve in rules.items():
        begin = time.process_time()
        schedules[name] = solve(inst)
        times[name] = time.process_time() - begin
    return algorithm, schedules, times


# ==========================================
# 3. Lower bounds and complete MIP start
# ==========================================
def ceil_div(a, b):
    return (a + b - 1) // b


def lower_bounds(inst):
    LB_theo = inst.P + inst.T_d
    total = sum(inst.w_int)
    removed = 0
    LB_cap = math.inf
    sorted_eligible = sorted(inst.eligible, key=lambda j: (-inst.w_int[j], j))
    for l in range(len(sorted_eligible) + 1):
        b = ceil_div(total - removed, inst.Wt_int)
        LB_cap = min(LB_cap, max(LB_theo, b * inst.T_t, l * inst.T_d))
        if l < len(sorted_eligible):
            removed += inst.w_int[sorted_eligible[l]]
    return LB_theo, LB_cap


def generate_warm_start(inst, schedule):
    start = dispatch_schedule(schedule.tasks, inst)
    n = inst.n
    if sorted(start['order']) != inst.jobs:
        raise ValueError('Schedule must contain every job exactly once')
    if not math.isclose(start['D_max'], schedule.makespan, rel_tol=1e-10, abs_tol=1e-9):
        raise ValueError('Tail-time makespan and decoded makespan differ')
    rank = {j: i for i, j in enumerate(start['order'])}
    start['sigma'] = {(j, k): int(rank[j] < rank[k])
                      for j in inst.jobs for k in inst.jobs if j != k}
    start['x'] = {(j, i): 0 for j in inst.jobs for i in range(n)}
    start['y'] = [0] * n
    start['z'] = [0] * n
    for i, b in enumerate(start['batches']):
        start['y'][i] = 1
        for j in b:
            start['x'][j, i] = 1
    for j in start['drone_jobs']:
        start['z'][j] = 1
    return start


def validate_warm_start(inst, s, full=True):
    n, jobs, p, M = inst.n, inst.jobs, inst.p, inst.M
    C, St, Sd, D = s['C'], s['St'], s['Sd'], s['D_max']
    x, y, z, sigma = s['x'], s['y'], s['z'], s['sigma']
    eps = 1e-8 + 1e-12 * M

    def le(a, b, name):
        if a > b + eps:
            raise ValueError(f'Infeasible warm start ({name}): {a} > {b}')
    if sorted(s['order']) != jobs:
        raise ValueError('Invalid production permutation')
    prev = 0.0
    for j in s['order']:
        le(prev + p[j], C[j], 'machine non-overlap')
        prev = C[j]
    used = set(s['drone_jobs'])
    for j in used:
        if j not in inst.eligible:
            raise ValueError('Ineligible drone job')
    prev = 0.0
    for i, b in enumerate(s['batches']):
        if not b or sum(inst.w_int[j] for j in b) > inst.Wt_int:
            raise ValueError('Invalid truck load')
        le(max(C[j] for j in b), St[i], 'truck release')
        le(prev, St[i], 'truck availability')
        prev = St[i] + inst.T_t
    le(prev, D, 'truck return')
    prev = 0.0
    for j in s['drone_jobs']:
        le(C[j], Sd[j], 'drone release')
        le(prev, Sd[j], 'drone availability')
        prev = Sd[j] + inst.T_d
    le(prev, D, 'drone return')
    le(D, M, 'upper bound M')
    if sum(y) < ceil_div(sum(inst.w_int[j] for j in inst.heavy), inst.Wt_int):
        raise ValueError('Invalid truck-batch lower bound')
    if not full:
        return
    # Full checks of C1--C17 and the added valid inequality.
    for j in jobs:
        le(p[j], C[j], 'C1')
        if z[j] + sum(x[j, i] for i in jobs) != 1:
            raise ValueError('C4')
        if j in inst.heavy and z[j] != 0:
            raise ValueError('C5')
        le(C[j] - M*(1-z[j]), Sd[j], 'C11')
        le(Sd[j] + inst.T_d - M*(1-z[j]), D, 'C14')
        le(Sd[j], M*z[j], 'C15')
        for k in jobs:
            if j != k:
                le(C[j], C[k]-p[k]+M*(1-sigma[j,k]), 'C2')
                if sigma[j,k]+sigma[k,j] != 1:
                    raise ValueError('C3')
                le(Sd[j]+inst.T_d-M*(3-z[k]-z[j]-sigma[j,k]), Sd[k], 'C12')
        for i in jobs:
            le(C[j]-M*(1-x[j,i]), St[i], 'C9')
    for i in jobs:
        if sum(inst.w_int[j]*x[j,i] for j in jobs) > inst.Wt_int*y[i]:
            raise ValueError('C6')
        if sum(x[j,i] for j in jobs) < y[i]:
            raise ValueError('C7')
        if i:
            if y[i] > y[i-1]:
                raise ValueError('C8')
            le(St[i-1]+inst.T_t-M*(1-y[i]), St[i], 'C10')
        le(St[i]+inst.T_t-M*(1-y[i]), D, 'C13')
        le(St[i], M*y[i], 'C15')
    if any(a not in (0, 1) for a in [*x.values(), *sigma.values(), *y, *z]):
        raise ValueError('C16')
    if min([*C, *St, *Sd, D]) < 0:
        raise ValueError('C17')


# ==========================================
# 4. Original MIP model + one valid inequality
# ==========================================
def solve_MIP(inst, start, time_limit, threads_limit, log_path=None):
    import gurobipy as gp
    from gurobipy import GRB
    jobs = batches = inst.jobs
    pairs = [(j, k) for j in jobs for k in jobs if j != k]
    p, w, M = inst.p, inst.w, inst.M
    with gp.Env(empty=True) as env:
        env.setParam('OutputFlag', int(log_path is not None))
        if log_path is not None:
            env.setParam('LogToConsole', 0)
            env.setParam('LogFile', str(log_path))
        env.start()
        with gp.Model('IPDS', env=env) as model:
            model.setParam('TimeLimit', time_limit)
            model.setParam('Threads', threads_limit)
            model.setParam('MIPGap', 0.005)
            model.setParam('Seed', 0)
            # Small positive processing times in the perturbed examples require
            # tighter numerical tolerances than the ordinary random instances.
            if inst.data['Testbed'] == 'Perturbed':
                model.setParam('IntFeasTol', 1e-9)
                model.setParam('FeasibilityTol', 1e-9)
            C = model.addVars(jobs, lb=0.0, vtype=GRB.CONTINUOUS, name='C')
            St = model.addVars(batches, lb=0.0, vtype=GRB.CONTINUOUS, name='St')
            Sd = model.addVars(jobs, lb=0.0, vtype=GRB.CONTINUOUS, name='Sd')
            D_max = model.addVar(lb=0.0, vtype=GRB.CONTINUOUS, name='D_max')
            sigma = model.addVars(pairs, vtype=GRB.BINARY, name='sigma')
            x = model.addVars(jobs, batches, vtype=GRB.BINARY, name='x')
            z = model.addVars(jobs, vtype=GRB.BINARY, name='z')
            y = model.addVars(batches, vtype=GRB.BINARY, name='y')
            model.addConstrs((C[j] >= p[j] for j in jobs), name='C1')
            model.addConstrs((C[j] <= C[k]-p[k]+M*(1-sigma[j,k]) for j,k in pairs), name='C2')
            model.addConstrs((sigma[j,k]+sigma[k,j] == 1 for j,k in pairs if j<k), name='C3')
            model.addConstrs((z[j]+x.sum(j,'*') == 1 for j in jobs), name='C4')
            model.addConstrs((z[j] == 0 for j in inst.heavy), name='C5')
            model.addConstrs((gp.quicksum(w[j]*x[j,i] for j in jobs) <= inst.W_t*y[i]
                              for i in batches), name='C6')
            model.addConstrs((x.sum('*',i) >= y[i] for i in batches), name='C7')
            model.addConstrs((y[i] <= y[i-1] for i in batches[1:]), name='C8')
            # Retain only the disclosed truck-batch valid inequality.
            model.addConstr(y.sum() >= ceil_div(sum(inst.w_int[j] for j in inst.heavy),
                                               inst.Wt_int), name='valid_inequality')
            model.addConstrs((St[i] >= C[j]-M*(1-x[j,i]) for j in jobs for i in batches), name='C9')
            model.addConstrs((St[i] >= St[i-1]+inst.T_t-M*(1-y[i]) for i in batches[1:]), name='C10')
            model.addConstrs((Sd[j] >= C[j]-M*(1-z[j]) for j in jobs), name='C11')
            model.addConstrs((Sd[k] >= Sd[j]+inst.T_d-M*(3-z[k]-z[j]-sigma[j,k])
                              for j,k in pairs), name='C12')
            model.addConstrs((D_max >= St[i]+inst.T_t-M*(1-y[i]) for i in batches), name='C13')
            model.addConstrs((D_max >= Sd[j]+inst.T_d-M*(1-z[j]) for j in jobs), name='C14')
            model.addConstrs((St[i] <= M*y[i] for i in batches), name='C15t')
            model.addConstrs((Sd[j] <= M*z[j] for j in jobs), name='C15d')
            model.setObjective(D_max, GRB.MINIMIZE)

            # Complete warm start, not just the assignment binaries.
            for var, values in ((C, start['C']), (St, start['St']), (Sd, start['Sd']),
                                (x, start['x']), (y, start['y']), (z, start['z']),
                                (sigma, start['sigma'])):
                for key in var:
                    var[key].Start = values[key]
            D_max.Start = start['D_max']
            model.update()
            model.optimize()
            obj = model.ObjVal if model.SolCount else None
            try:
                bound = model.ObjBound
            except (AttributeError, gp.GurobiError):
                bound = None
            if bound is not None and (not math.isfinite(bound) or abs(bound) >= GRB.INFINITY):
                bound = None
            gap = model.MIPGap * 100 if model.SolCount else None
            if gap is not None and not math.isfinite(gap):
                gap = None
            # Do not silently substitute a heuristic value for a Gurobi incumbent.
            tol = 1e-6 + 1e-8 * start['D_max']
            warning = ''
            if obj is None:
                warning = 'No Gurobi incumbent despite feasible MIP start'
            elif obj > start['D_max'] + tol:
                warning = 'Gurobi incumbent worse than supplied start'
            if bound is not None and bound > start['D_max'] + tol:
                warning += ('; ' if warning else '') + 'Gurobi bound exceeds feasible start'
                raise RuntimeError(warning)
            return {'Status': model.Status, 'SolCount': model.SolCount,
                    'Obj_Gurobi': obj, 'LB_Gurobi': bound, 'MIP_Gap(%)': gap,
                    'Time(s)': model.Runtime, 'MIP_Warning': warning}


# ==========================================
# 5. Result formatting (CSV, original style)
# ==========================================
def resource_stats(schedule, inst):
    batches = [b for v, b in schedule.tasks if v == 't']
    l = sum(v == 'd' for v, _ in schedule.tasks)
    return (len(batches), l,
            100*l/len(inst.eligible) if inst.eligible else None,
            100*sum(inst.w_int[j] for b in batches for j in b)/(len(batches)*inst.Wt_int)
            if batches else None)


def instance_key(data):
    label = '|'.join(str(data.get(k, '')) for k in
                     ('Problem','Testbed','n','Distribution','Wd','v','Instance_ID',
                      'Time_Level','Remark','Perturbation','T_d','T_t'))
    digest = hashlib.sha256(json.dumps(data, sort_keys=True, separators=(',', ':')).encode()).hexdigest()[:16]
    return label + '|' + digest


def solve_instance_worker(args):
    instance_data, time_limit, threads_limit, heuristic_only, log_path = args
    inst = Instance(instance_data)
    algorithm, schedules, times = evaluate_heuristics(inst)
    start = generate_warm_start(inst, schedules['Proposed'])
    validate_warm_start(inst, start, full=True)
    LB_theo, LB_cap = lower_bounds(inst)
    mip = {'Status': 'HEURISTIC_ONLY', 'SolCount': None, 'Obj_Gurobi': None,
           'LB_Gurobi': None, 'MIP_Gap(%)': None, 'Time(s)': None, 'MIP_Warning': ''}
    if not heuristic_only:
        mip = solve_MIP(inst, start, time_limit, threads_limit, log_path)
    LB_best = max(LB_cap, mip['LB_Gurobi'] if mip['LB_Gurobi'] is not None else -math.inf)
    # Use unrounded values for ALL gap computations (including n=20).
    res = {'Instance_ID': instance_data['Instance_ID'], 'Distribution': instance_data['Distribution'],
           'n': inst.n, 'W_d': inst.W_d, 'v': instance_data['v'], 'Status': mip['Status']}
    for name in ALGORITHMS:
        res['Mksp_'+name] = schedules[name].makespan if name in schedules else None
    res.update(Obj_Gurobi=mip['Obj_Gurobi'], LB_Gurobi=mip['LB_Gurobi'], LB_Theo=LB_theo,
               LB_Cap=LB_cap, LB_Best=LB_best)
    res['MIP_Gap(%)'] = mip['MIP_Gap(%)']
    res['Time(s)'] = mip['Time(s)']
    for name in ALGORITHMS:
        res['Gap_'+name+'(%)'] = (schedules[name].makespan-LB_best)/LB_best*100 if name in schedules else None
    res.update(Problem=inst.problem, Testbed=instance_data['Testbed'],
               W_t=inst.W_t, T_t=inst.T_t, T_d=inst.T_d,
               Time_Level=instance_data.get('Time_Level','High' if instance_data['Testbed']=='Base' else ''),
               Remark=instance_data.get('Remark'), Perturbation=instance_data.get('Perturbation'),
               Algorithm=algorithm, p_min=inst.p_min if math.isfinite(inst.p_min) else None,
               n_eligible=len(inst.eligible), SolCount=mip['SolCount'],
               MIP_Start=start['D_max'], MIP_Warning=mip['MIP_Warning'],
               Time_Limit=time_limit, Threads=threads_limit, MIPGap_Setting=0.005,
               IntFeasTol_Setting=1e-9 if instance_data['Testbed']=='Perturbed' else 1e-5,
               FeasibilityTol_Setting=1e-9 if instance_data['Testbed']=='Perturbed' else 1e-6,
               Instance_Key=instance_key(instance_data))
    res['Eligible(%)'] = 100*len(inst.eligible)/inst.n
    for name in ALGORITHMS:
        res['CPU_'+name+'(s)'] = times.get(name)
        b,l,dar,tlu = resource_stats(schedules[name],inst) if name in schedules else (None,)*4
        res['TB_'+name], res['Drone_Jobs_'+name] = b,l
        res['DAR_'+name+'(%)'], res['TLU_'+name+'(%)'] = dar,tlu
        if name != 'Proposed':
            res['Improvement_vs_'+name+'(%)'] = (100*(schedules[name].makespan-schedules['Proposed'].makespan)
                                                    /schedules[name].makespan if name in schedules else None)
    # Keep full precision in CSV; round only in manuscript tables.
    return res


# ==========================================
# 6. Parallel experiments: 3 workers / 2 threads
# ==========================================
def default_time_limit(n):
    return 3600 if n <= 20 else 600


def resolve_input(json_file, instances_dir=None):
    p = Path(json_file)
    candidates = [p]
    if instances_dir is not None:
        candidates.append(Path(instances_dir)/p.name)
    candidates.extend([HERE.parent/'Instances'/p.name, HERE/p.name])
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(f'Cannot locate {json_file}; use --instances-dir or --file with full path')


def run_parallel_experiments(json_file, target_n=20, time_limit=None,
                             num_workers=3, threads_per_job=2, output_dir=None,
                             instances_dir=None, heuristic_only=False, overwrite=False,
                             save_logs=False):
    path = resolve_input(json_file, instances_dir)
    with path.open(encoding='utf-8') as f:
        all_instances = json.load(f)
    target = [inst for inst in all_instances if inst['n'] == target_n]
    if not target:
        raise ValueError(f'No n={target_n} instances in {path.name}')
    time_limit = default_time_limit(target_n) if time_limit is None else time_limit
    prob, testbed = target[0]['Problem'], target[0]['Testbed']
    if any((x['Problem'],x['Testbed']) != (prob,testbed) for x in target):
        raise ValueError('Mixed problem/testbed in input file')
    folder = {'Base': f'Results_for_{prob}', 'Correlated': f'Correlated_results_for_{prob}',
              'Time_Ratio': f'Time_Ratio_results_for_{prob}', 'Perturbed': f'Perturbed_results_for_{prob}'}[testbed]
    out = Path(output_dir) if output_dir else HERE/'Results'
    out = out/folder
    out.mkdir(parents=True, exist_ok=True)
    suffix = '_heuristic' if heuristic_only else ''
    csv_file = out/f'results_n{target_n}_parallel_{prob}_{testbed.lower()}_{time_limit}s{suffix}.csv'
    # Write each completed result immediately, so interruption need not lose hours of work.
    expected_keys = {instance_key(x) for x in target}
    if len(expected_keys) != len(target):
        raise ValueError('Duplicate instance keys')
    results = []
    if csv_file.exists() and not overwrite:
        with csv_file.open(newline='', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            if 'Instance_Key' not in (reader.fieldnames or []):
                raise ValueError('Incompatible old CSV: choose a new output directory or --overwrite')
            results = list(reader)
        keys = [r['Instance_Key'] for r in results]
        if len(keys)!=len(set(keys)) or not set(keys)<=expected_keys:
            raise ValueError('Existing results do not match instance keys; use --overwrite')
        if any(int(r['Threads']) != threads_per_job or int(r['Time_Limit']) != time_limit for r in results):
            raise ValueError('Solver settings changed; use --overwrite or new output directory')
    elif overwrite and csv_file.exists():
        csv_file.unlink()
    if csv_file.exists() and not results:
        csv_file.unlink()  # handle a previous interruption immediately after writing the header
    done = {r['Instance_Key'] for r in results}
    pending = [x for x in target if instance_key(x) not in done]
    logs = out/'logs'
    if save_logs and not heuristic_only:
        logs.mkdir(exist_ok=True)
    tasks = []
    for idx, inst in enumerate(pending):
        log_path = None
        if save_logs and not heuristic_only:
            digest = hashlib.sha256(instance_key(inst).encode()).hexdigest()[:16]
            log_path = str(logs/f'{prob}_{testbed}_n{target_n}_{time_limit}s_{digest}.log')
        tasks.append((inst,time_limit,threads_per_job,heuristic_only,log_path))
    print(f'{path.name}, n={target_n}, time limit={time_limit}s, completed={len(done)}, pending={len(tasks)}',flush=True)
    if tasks:
        with csv_file.open('a',newline='',encoding='utf-8') as f:
            writer = None
            with Pool(processes=num_workers) as pool:
                for res in pool.imap_unordered(solve_instance_worker,tasks,chunksize=1):
                    if writer is None:
                        writer = csv.DictWriter(f,fieldnames=list(res))
                        if not results:
                            writer.writeheader()
                        elif list(results[0]) != list(res):
                            raise ValueError('Existing CSV schema differs; use --overwrite')
                    writer.writerow(res)
                    f.flush()
                    results.append(res)
                    print(f"{len(results)}/{len(target)} ID={res['Instance_ID']} "
                          f"{res['Algorithm']} Mksp={res['Mksp_Proposed']:.8g} "
                          f"LB={res['LB_Best']:.8g} Status={res['Status']} "
                          f"{res['MIP_Warning']}",flush=True)
    # Preserve original sort order, extending it with new scenario identifiers.
    results.sort(key=lambda r: (str(r['Distribution']),float(r['v']),float(r['W_d']),
                                str(r['Time_Level']),str(r['Remark']),str(r['Perturbation']),int(r['Instance_ID'])))
    tmp = csv_file.with_suffix('.tmp')
    with tmp.open('w',newline='',encoding='utf-8') as f:
        writer = csv.DictWriter(f,fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    os.replace(tmp,csv_file)
    print(f'CSV saved: {csv_file}',flush=True)
    return csv_file


def main():
    parser = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--file', default='base_instances_P3.json')
    parser.add_argument('--n', type=int, default=None, help='Omit to run all sizes in selected file')
    parser.add_argument('--all', action='store_true', help='Run all six datasets')
    parser.add_argument('--instances-dir', type=Path)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--time-limit',type=int,default=None)
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--threads',type=int,default=2)
    parser.add_argument('--heuristic-only',action='store_true')
    parser.add_argument('--overwrite',action='store_true')
    parser.add_argument('--save-logs',action='store_true')
    args = parser.parse_args()
    if args.workers<1 or args.threads<1 or (args.time_limit is not None and args.time_limit<1):
        parser.error('workers, threads and time limit must be positive')
    if not args.heuristic_only:
        try:
            import gurobipy
        except ImportError:
            parser.error('Install gurobipy and configure a Gurobi license, or use --heuristic-only')
    for file in FILES if args.all else [args.file]:
        path=resolve_input(file,args.instances_dir)
        with path.open(encoding='utf-8') as f:
            sizes=sorted({inst['n'] for inst in json.load(f)})
        if args.n is not None:
            if args.n not in sizes:
                if args.all:
                    continue
                parser.error(f'n={args.n} absent from {file}')
            sizes=[args.n]
        for n in sizes:
            run_parallel_experiments(path,n,args.time_limit,args.workers,args.threads,
                                     args.output_dir,args.instances_dir,args.heuristic_only,
                                     args.overwrite,args.save_logs)


if __name__ == '__main__':
    freeze_support()
    main()
