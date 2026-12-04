"""CPU CIFAR pilot comparing endpoint probes with measured rollout transitions."""
import argparse
import math
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from threading import Lock
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.func import functional_call

from adams_rollout import coefficients
from adams_search import leaf_losses, unit
from coordinate_experts import CoordinateExperts, NAMES as COORD_NAMES
from mcts_history import TOKEN_SIZE, WINDOW, HistoryEncoder, moments, native_move, transition_token, sequence
from path_alpha import PowerLawSolver
from cifar10 import classifier, evaluate, images, load_data


ORDERS = (.25, .5, .75, 1.)
PURE = torch.eye(5)
MIX = torch.stack([*PURE, *((PURE[i]+PURE[i+1])/2 for i in range(1,4)),
                   *((PURE[0]+PURE[i])/2 for i in range(1,5))])
FACTORS = (1/16, 1/4, 1, 4, 16)
NAMED_ACTIONS = tuple(torch.cat((mix, torch.tensor([math.log(factor), 1.])))
                      for factor in FACTORS for mix in MIX)


@dataclass
class State:
    offset: torch.Tensor
    gradient: torch.Tensor
    loss: float
    records: tuple  # (actual or simulated displacement, gradient change)
    actions: torch.Tensor  # exponentially weighted mixture, log multiplier, simulated flag

    history: tuple = ()
    stats: tuple | None = None
    observed: tuple = (True,True)


class Search:
    def __init__(self, seed, simulations, depth, gradient_bias_steps=100, planner="fixed", pool=None, workers=1, named_actions=False, architecture="original", extra_experts=False, history_input="rich", coordinate_objective=None, parameter_sizes=None):
        self.history_input = history_input
        self.architecture = architecture
        self.extra_experts = extra_experts
        self.action_menu = NAMED_ACTIONS
        if extra_experts:
            # Keep multiplier at index 5 and provenance at the last index.
            self.action_menu = tuple(torch.cat((a[:6],torch.zeros(2),a[-1:])) for a in NAMED_ACTIONS)
            self.action_menu += tuple(torch.tensor([0.]*6+flags+[1.]) for flags in ([1.,0.],[0.,1.]))
        self.coordinate = None
        if coordinate_objective:
            self.coordinate = CoordinateExperts(coordinate_objective,parameter_sizes,seed)
            self.action_menu = tuple(torch.cat((a[:-1],torch.zeros(3),a[-1:])) for a in self.action_menu)
            self.action_menu += tuple(torch.cat((torch.zeros(8),flag,torch.ones(1))) for flag in torch.eye(3))
        self.history = ()
        self.stats = None
        self.last_observation = None
        self.adam_lr = .003
        self.named_actions = named_actions
        self.planner = planner
        self.pool = pool
        self.workers = workers
        self.early_batch = False
        self.gradient_bias_steps = gradient_bias_steps
        self.updates = 0
        self.rng = torch.Generator().manual_seed(seed)
        self.simulations = simulations
        self.depth = depth
        if architecture != 'original':
            self.encoder = HistoryEncoder(architecture,TOKEN_SIZE+(3 if self.coordinate else 0))
        else:
            self.encoder = nn.Sequential(nn.Linear(10 if named_actions else 19, 24), nn.Tanh())
        self.heads = nn.Linear(24, 2*len(self.action_menu) if named_actions else 2)
        nn.init.zeros_(self.heads.weight)
        nn.init.zeros_(self.heads.bias)
        self.value_examples = 0
        self.absolute_error = 0.
        self.persistence_error = 0.
        self.opt = torch.optim.Adam([*self.encoder.parameters(), *self.heads.parameters()], lr=.001)
        self.records = ()
        self.actions = torch.zeros(len(self.action_menu[0]))
        self.previous = None
        self.pending_actions = []

    def policy_offset(self, actions):
        offset = torch.zeros(len(actions))
        if self.updates >= self.gradient_bias_steps:
            return offset
        weights = torch.stack(actions)
        short_downhill = (weights[:,0] == 1) & (weights[:,5] == math.log(min(FACTORS)))
        others = ~short_downhill
        if short_downhill.any() and others.any():
            offset[short_downhill] = math.log(.9)
            offset[others] = math.log(.1/others.sum().item())
        return offset * (1 - self.updates/self.gradient_bias_steps)

    @staticmethod
    def history_fit(s):
        g = s.gradient
        down = -unit(g)
        norm = g.norm()
        field = 10 * down
        nodes = torch.zeros(1, dtype=torch.float64)
        rates = g.new_empty(0, len(g))
        if s.records:
            moves, changes = (torch.stack(seq) for seq in zip(*s.records))
            sizes = moves.norm(dim=1).clamp_min(1e-10)
            ages = sizes.flip([0]).cumsum(0).flip([0])
            weights = ages.pow(-.25)
            weights /= weights.sum()
            proj = moves @ down
            field = ((weights*proj) @ changes + .001*down) / ((weights*proj.square()).sum()+.0001)
            nodes = torch.cat((-ages.double(), nodes))
            rates = changes / sizes[:,None]
        def response(direction):
            if not s.records:
                return 10*direction
            proj = moves @ direction
            return ((weights*proj) @ changes + .001*direction)/((weights*proj.square()).sum()+.0001)

        curvature = down.dot(field).clamp_min(5.)
        h = max((norm/curvature).item(), 1e-10)
        return down, norm, h, nodes, rates, field, response

    def _node_builder(self, s, remaining):
        g = s.gradient
        down,norm,h,nodes,rates,field,response = self.history_fit(s)
        features, banks, candidate_ids, actions = [], [], [], []
        # Only the five shared experts are parameter-sized. Evaluate mixture
        # norms, cosine similarities and slope projections in expert space.
        for factor in FACTORS:
            length = h*factor
            table = torch.stack([coefficients(nodes,length,q,False)[:-1] for q in ORDERS]).float()
            past = table[:,:-1] @ rates
            current = table[:,-1:]
            experts, norms, cosines, alignment, projections = yield (g,down,past,current,field)
            keep = []
            bank = len(banks)
            banks.append((experts, past.mean(0), current.mean(), length))
            duplicate = (cosines > 1-0.5e-10).tolist()
            for i,norm_i in enumerate(norms.tolist()):
                if norm_i >= .5e-12 and not any(duplicate[i][j] for j in keep):
                    keep.append(i)
            rows = len(keep)
            common = g.new_tensor([s.loss, math.log1p(norm.item()), math.log(h)])
            desc = torch.cat((MIX[keep],g.new_full((rows,1),math.log(factor))),dim=1)
            summary = torch.stack((alignment[keep].float(),
                                   g.new_full((rows,),remaining/self.depth),
                                   (projections[keep]*length).asinh().float()),dim=1)
            features.append(torch.cat((s.actions.expand(rows,-1),desc,common.expand(rows,-1),summary),dim=1))
            actions.extend(torch.cat((desc,g.new_ones(rows,1)),dim=1).unbind())
            candidate_ids.extend((bank,i) for i in keep)

        def transition(a):
            bank,i = candidate_ids[a]
            experts,past,current,length = banks[bank]
            direction = unit(MIX[i] @ experts)
            return length*direction, g + past + current*response(direction), length

        f = torch.cat(features)
        return dict(features=f, offset=self.policy_offset(actions),
                    visits=torch.zeros(len(f)), total=torch.zeros(len(f)), children={},
                    transition=transition, actions=actions)

    @staticmethod
    def expert_geometry(g, down, past, current, field):
        # Leading dimensions are optional. Keeping the scalar-history fit in
        # its original precision matters for nearly cancelling expert mixtures.
        predicted = g.unsqueeze(-2) + past + current*field.unsqueeze(-2)
        experts = torch.cat((down.unsqueeze(-2), -unit(predicted)), dim=-2)
        basis, coords = torch.linalg.qr(experts.transpose(-1,-2).double(), mode='reduced')
        rays = MIX.double() @ coords.transpose(-1,-2)
        norms = rays.norm(dim=-1)
        normalized = rays / norms.unsqueeze(-1).clamp_min(1e-12)
        cosines = normalized @ normalized.transpose(-1,-2)
        projections = normalized @ (basis.transpose(-1,-2) @ predicted.mean(-2).double().unsqueeze(-1))
        alignment = normalized @ coords[...,:1]
        return experts,norms,cosines,alignment.squeeze(-1),projections.squeeze(-1)

    def named_node(self, state, remaining):
        # Output index fixes the direction mixture and length. Neither the
        # head nor PUCT needs a parameter-sized move to assign it a visit.
        g = state.gradient
        features = torch.cat((state.actions, g.new_tensor([
            state.loss, math.log1p(g.norm().item()), remaining/self.depth])))[None]
        if self.architecture != 'original':
            features = sequence(state, remaining/self.depth, self.history_input)
        fit = None
        lengths = {}

        def transition(action):
            nonlocal fit
            if fit is None:
                fit = self.history_fit(state)
            down,_,h,nodes,rates,field,response = fit
            if action >= len(NAMED_ACTIONS):
                if action>=len(NAMED_ACTIONS)+2:
                    delta = self.coordinate.propose(action-len(NAMED_ACTIONS)-2,state,h)
                else:
                    delta = native_move(state.stats, action==len(NAMED_ACTIONS), self.adam_lr)
                length = delta.norm().item()
                if length == 0:
                    return delta,g,0.
                table = torch.stack([coefficients(nodes,length,q,False)[:-1] for q in ORDERS]).float()
                w = table.mean(0)
                future = g + w[:-1] @ rates + w[-1]*response(delta/length)
                return delta,future,length
            length_id, mixture_id = divmod(action,len(MIX))
            if length_id not in lengths:
                length = h*FACTORS[length_id]
                table = torch.stack([coefficients(nodes,length,q,False)[:-1] for q in ORDERS]).float()
                past = table[:,:-1] @ rates
                current = table[:,-1:]
                lengths[length_id] = length,past,current
            length,past,current = lengths[length_id]
            mixture = MIX[mixture_id]
            direction = mixture[0]*down
            for i in mixture[1:].nonzero().flatten().tolist():
                predicted = g + past[i] + current[i]*field
                direction = direction - mixture[i+1]*unit(predicted)
            # A named mixture can cancel exactly. Resolve this label to the
            # downhill direction, keeping its distinct visit and value stats.
            direction = unit(direction) if direction.norm() >= 1e-12 else down
            future = g + past.mean(0) + current.mean()*response(direction)
            return length*direction,future,length

        count = len(self.action_menu)
        return dict(features=features, offset=self.policy_offset(self.action_menu),
                    visits=torch.zeros(count), total=torch.zeros(count), children={},
                    transition=transition, actions=self.action_menu)

    def scores(self, features):
        return self.heads(self.encoder(features)).reshape(-1,2)

    def prepare_node(self, state, remaining):
        if self.named_actions:
            return self.named_node(state,remaining)
        builder = self._node_builder(state,remaining)
        inputs = next(builder)
        while True:
            try:
                inputs = builder.send(self.expert_geometry(*inputs))
            except StopIteration as done:
                return done.value

    @torch.no_grad()
    def prepare_batch(self, requests):
        # Nodes in one wave share every factor, but have distinct histories.
        # Batch the forecast and tall QR across nodes, one factor at a time.
        builders = [self._node_builder(state,remaining) for state,remaining in requests]
        pending = [next(builder) for builder in builders]
        nodes = []
        for _ in FACTORS:
            inputs = (torch.stack(parts) for parts in zip(*pending))
            geometry = self.expert_geometry(*inputs)
            pending = []
            for builder,result in zip(builders,zip(*geometry)):
                try:
                    pending.append(builder.send(result))
                except StopIteration as done:
                    nodes.append(done.value)
        return nodes

    @torch.no_grad()
    def predict_nodes(self, nodes):
        if not nodes:
            return
        features = [node['features'] for node in nodes]
        outputs = self.scores(torch.cat(features))
        for node, scores in zip(nodes, outputs.split([len(n['actions']) for n in nodes])):
            logits, node['value'] = scores.T
            node['prior'] = (logits+node['offset']).softmax(0)

    def expand(self, state, remaining):
        node = self.prepare_node(state, remaining)
        self.predict_nodes([node])
        return node

    def step(self, grad, loss, measure, mode, execution="first", batch_measure=None):
        self.step_metrics = "chosen_experts=none value_labels=0"
        if self.coordinate:
            self.coordinate.observe(grad)
        if grad.norm() < 1e-10:
            return torch.zeros_like(grad)
        if self.previous is not None:
            old, move = self.previous
            self.records = (*self.records[-19:], (move, grad-old))
        zero = torch.zeros_like(grad)
        base = loss if mode == "forecast" else measure(zero, False)[0]
        endpoint_examples = []
        if self.extra_experts:
            self.stats = moments(self.stats,grad)
        if self.last_observation is not None:
            action, before = self.last_observation
            old, move = self.previous
            token = transition_token(action,move,before,loss,old,grad,True,True)
            self.history = (*self.history[-(WINDOW-1):],token)
        root_state = State(zero, grad, loss, self.records, self.actions,self.history,self.stats)
        root = self.expand(root_state, self.depth)
        # Guarantee several distinct root trials before PUCT allocates revisits.
        trials = min(len(root['prior']), max(1, self.simulations//2))
        opening = torch.multinomial(root['prior'], trials, replacement=False, generator=self.rng)
        frontier = self.planner == 'frontier'
        best_cost = math.inf
        best_path = None
        max_depth = 0
        rejected = 0

        def priorities(node):
            counts = node['visits']
            q = torch.where(counts>0, node['total']/counts.clamp_min(1), node['value'])
            return q + node['prior']*(1+counts.sum()).sqrt()/(1+counts)

        def simulate(job):
            first, seed = job
            rng = self.rng if self.workers == 1 else torch.Generator().manual_seed(seed)
            state, node = root_state, root
            path, examples = [], []
            rollout = False
            lowest, best_prefix = math.inf, None
            while True:
                if not path:
                    a = first
                elif rollout:
                    a = torch.multinomial(node['prior'], 1, generator=rng).item()
                else:
                    a = priorities(node).argmax().item()
                parent_cost = state.loss if path else base
                path.append((node,a,parent_cost))
                cached = node['children'].get(a)
                fresh = cached is None
                level = len(path)
                request = None
                if fresh:
                    rollout = True
                    delta, future, length = node['transition'](a)
                    offset = state.offset + delta
                    stop = frontier or level == self.depth
                    probe = mode in ('every','hybrid') or (mode=='endpoint' and (stop or execution=='best'))
                    if probe:
                        request = offset, mode in ('every','hybrid') and not stop
                observation = yield request
                subtree = None
                if fresh:
                    if probe:
                        cost, measured = observation
                        if measured is not None:
                            future = measured
                    else:
                        cost = state.loss + (.5*(state.gradient+future)).dot(delta).item()
                    record = node['actions'][a].clone()
                    record[-1] = float(mode in ('endpoint','forecast'))
                    child = State(offset,future,cost,(*state.records[-19:],(delta,future-state.gradient)),
                                  .5*(state.actions+record))
                    valid = math.isfinite(cost) and math.isfinite(future.norm().item()) and math.isfinite(offset.norm().item())
                    if valid:
                        if stop and probe:
                            examples.append((first, base-cost))
                        if self.architecture != 'original':
                            child.observed = (probe,probe and measured is not None)
                            if self.history_input == 'old':
                                token = node['features'][0,-1].clone()
                            else:
                                token = transition_token(record,delta,parent_cost,cost,state.gradient,future,*child.observed)
                            child.history = (*state.history[-(WINDOW-1):],token)
                        if self.extra_experts:
                            child.stats = moments(state.stats,future)
                        if frontier or not stop:
                            subtree = (child,self.depth if frontier else self.depth-level)
                    else:
                        child.loss = math.inf
                subtree = yield subtree
                if fresh:
                    cached = child,subtree
                    node['children'][a] = cached
                state,node = cached
                if state.loss < lowest:
                    lowest, best_prefix = state.loss, list(path)
                if node is None or (frontier and fresh):
                    break
            # The frontier value head estimates further gain. The actual
            # endpoint label and the best-node criterion use arrival loss.
            cost = state.loss
            if frontier and node is not None:
                cost -= (node['prior'] @ node['value']).item()
            return path,cost,examples,lowest,best_prefix

        def run_wave(jobs):
            # Each active traversal yields twice per level: its optional probe,
            # then its optional child state for preparation and inference. Cached edges
            # participate in the barriers without requesting work.
            active = []
            results = [None]*len(jobs)
            for i,job in enumerate(jobs):
                traversal = simulate(job)
                active.append((i,traversal,next(traversal)))
            while active:
                observations = [None]*len(active)
                forward_only = []
                for j,(_,_,request) in enumerate(active):
                    if request is not None:
                        if batch_measure is not None and not request[1]:
                            forward_only.append(j)
                        else:
                            observations[j] = measure(*request)
                if forward_only:
                    offsets = torch.stack([active[j][2][0] for j in forward_only])
                    losses = batch_measure(offsets)
                    for j,cost in zip(forward_only,losses):
                        observations[j] = cost,None
                requests = [traversal.send(obs) for (_,traversal,_),obs in zip(active,observations)]
                fresh_requests = [r for r in requests if r is not None]
                if self.early_batch and len(fresh_requests)>1:
                    nodes = self.prepare_batch(fresh_requests)
                else:
                    nodes = [self.prepare_node(*r) for r in fresh_requests]
                self.predict_nodes(nodes)
                prepared = iter(nodes)
                following = []
                for (i,traversal,_),request in zip(active,requests):
                    subtree = next(prepared) if request is not None else None
                    try:
                        following.append((i,traversal,traversal.send(subtree)))
                    except StopIteration as done:
                        results[i] = done.value
                active = following
            return results

        def run_single(job):
            return run_wave([job])[0]

        completed = 0
        while completed < self.simulations:
            # Reserve distinct root branches per wave. Each subtree has one
            # writer. Merge backups in dispatch order before selecting again.
            jobs = []
            scores = priorities(root)
            while len(jobs) < min(self.workers,len(scores),self.simulations-completed):
                index = completed+len(jobs)
                a = opening[index].item() if index < trials else scores.argmax().item()
                scores[a] = -torch.inf
                seed = torch.randint(2**31,(),generator=self.rng).item() if self.workers>1 else 0
                jobs.append((a,seed))
            if self.pool:
                results = self.pool.map(run_single,jobs)
            else:
                results = run_wave(jobs)
            for path,cost,examples,lowest,prefix in results:
                rejected += int(not math.isfinite(cost))
                for parent, action, parent_cost in path:
                    parent['visits'][action] += 1
                    parent['total'][action] += parent_cost-cost
                endpoint_examples.extend(examples)
                max_depth = max(max_depth,len(path))
                if lowest < best_cost:
                    best_cost,best_path = lowest,prefix
            completed += len(jobs)
        # Follow visited children only. A tie in visits goes to higher mean gain.
        node = root
        records = []
        while node is not None and node['visits'].sum() > 0:
            available = node['visits'].clone()
            for idx,(candidate,_) in node['children'].items():
                if not math.isfinite(candidate.loss):
                    available[idx] = 0
            if available.max()==0:
                if not records:
                    raise FloatingPointError('all visited root moves were nonfinite')
                break
            most = available == available.max()
            returns = node['total']/node['visits'].clamp_min(1)
            candidates = most.nonzero().flatten()
            edge = candidates[returns[candidates].argmax()].item()
            if not records:
                selected = edge
            records.append(node['actions'][edge])
            end_state, node = node['children'][edge]
            if execution == 'first':
                break
        if execution == 'best':
            selected = best_path[0][1]
            records = [n['actions'][a] for n,a,_ in best_path]
            parent,edge,_ = best_path[-1]
            end_state = parent['children'][edge][0]
        move = end_state.offset
        logits, values = self.scores(root['features']).T
        objective = -(logits+root['offset']).log_softmax(0)[selected]
        action = root['actions'][selected]
        names = ('gradient', *(f'adams{order:g}' for order in ORDERS))
        def mixture(record):
            if len(record)>=9 and record[6]: return 'adam'
            if len(record)>=9 and record[7]: return 'momentum'
            for name,flag in zip(COORD_NAMES,record[8:-1]):
                if flag: return name
            return '+'.join(f'{name}:{float(weight):g}' for name,weight in zip(names,record[:5]) if weight)
        route = '/'.join(f'{mixture(r)}@{math.exp(r[5].item()):g}' for r in records)
        predicted_action = root['prior'].argmax().item()
        prior_only = root['offset'].softmax(0)
        self.step_metrics = (
            f'rejected_rollouts={rejected} max_depth={max_depth} executed_depth={len(records)} executed_route={route} chosen_experts={mixture(action)} multiplier={math.exp(action[5].item()):g} '
            f'policy_top1={int(predicted_action == selected)} policy_nll={objective.item():.6g} '
            f'prior_top1={int(prior_only.argmax().item() == selected)} '
            f'prior_nll={-prior_only[selected].log().item():.6g}')
        if mode == 'forecast':
            # Only executed actions get measured targets. At depth D, the
            # current real minibatch loss completes the label from D moves ago.
            # A named head takes one state and indexes its chosen output.
            feature = root['features'][0 if self.named_actions else selected]
            output_id = selected if self.named_actions else 0
            self.pending_actions.append((feature.clone(),output_id,loss,root['value'][selected].clone()))
            delay = 1 if execution != 'first' else self.depth
            if len(self.pending_actions) > delay:
                features, output_id, initial_loss, issued = self.pending_actions.pop(0)
                predictions = self.scores(features.unsqueeze(0))[output_id:output_id+1,1]
                targets = predictions.new_tensor([initial_loss-loss])
            else:
                predictions = targets = values[:0]
        elif endpoint_examples:
            indices, labels = zip(*endpoint_examples)
            targets = values.new_tensor(labels)
            predictions = values[list(indices)]
            issued = root['value'][list(indices)]
        else:
            predictions = targets = values[:0]
        self.step_metrics += f' value_labels={targets.numel()}'
        if targets.numel():
            error = (issued-targets).abs()
            signs = (issued.sign()==targets.sign()).float()
            self.step_metrics += (f' value_step_mae={error.mean().item():.6g}'
                                  f' zero_gain_step_mae={targets.abs().mean().item():.6g}'
                                  f' value_sign_accuracy={signs.mean().item():.6g}')
            self.value_examples += targets.numel()
            self.absolute_error += error.sum().item()
            self.persistence_error += targets.abs().sum().item()
            objective = objective + F.smooth_l1_loss(predictions,targets)
        self.opt.zero_grad()
        objective.backward()
        self.opt.step()
        self.updates += 1
        for index, action_record in enumerate(records):
            record = action_record.clone()
            record[-1] = float(index+1 < len(records))
            self.actions = .5*(self.actions+record)
        if self.architecture != 'original' and self.history_input == 'old':
            self.history = (*self.history[-(WINDOW-1):],root['features'][0,-1].clone())
        elif self.architecture != 'original':
            # One real displacement may aggregate several simulated edges.
            self.last_observation = (torch.stack(records).mean(0),loss)
        if self.coordinate:
            h=self.history_fit(root_state)[2]
            self.coordinate.record(root_state,move,h)
            self.step_metrics += ' '+self.coordinate.metrics
        self.previous = grad,move
        return move


def run(args, data, mode, pool=None):
    torch.manual_seed(args.seed)
    architecture = getattr(args,'architecture','original')
    extra_experts = getattr(args,'extra_experts',False)
    coordinate_objective = getattr(args,'coordinate_objective',None)
    history_input = 'old' if architecture=='original' else getattr(args,'history_input','rich')
    print(f'{mode} seed={args.seed} coordinate_objective={coordinate_objective} architecture={architecture} history_input={history_input} extra_experts={extra_experts} named_actions={getattr(args,'named_actions',False)} planner={args.planner} workers={args.workers} lockstep={args.lockstep} batch_prepare={getattr(args,'batch_prepare',False)} depth={args.depth} batch_size={args.batch} simulations={args.simulations} execution={args.execution} factors={FACTORS} gradient_bias_steps={args.gradient_bias_steps}',flush=True)
    model = classifier()
    params = dict(model.named_parameters())
    sizes = [p.numel() for p in params.values()]
    search = Search(args.seed+2,args.simulations,args.depth,args.gradient_bias_steps,args.planner,pool,args.workers,getattr(args,'named_actions',False),architecture,extra_experts,history_input,coordinate_objective,sizes)
    search.early_batch = getattr(args,'batch_prepare',False)
    if mode == 'path':
        baseline = PowerLawSolver('path', False, history_length=32)
        baseline.alpha.fill_(.25)
        baseline.factor = 4.
    split = torch.randperm(len(data[1]),generator=torch.Generator().manual_seed(481))
    valid, train = split[:args.valid], split[5000:]
    rng = torch.Generator().manual_seed(args.seed+1)
    pilot_size = args.batch if mode=='hybrid' else args.pilot
    if mode=='hybrid' and (args.pilot > pilot_size or args.batch+pilot_size > len(train)):
        raise ValueError('hybrid requires an endpoint subset and two disjoint full batches')
    adam_stats = None
    calls = backwards = 0
    start = time.monotonic()
    batches_per_epoch = math.ceil(len(train)/args.batch)
    steps = args.epochs*batches_per_epoch if args.epochs else args.steps
    validation_seconds = 0.
    for step in range(steps):
        epoch, batch = divmod(step, batches_per_epoch)
        if args.epochs:
            if batch == 0:
                order = train[torch.randperm(len(train), generator=rng)]
            begin = batch*args.batch
            main = order[begin:begin+args.batch]
            # A disjoint pilot from the same training permutation, wrapping at epoch end.
            indices = (begin+len(main)+torch.arange(pilot_size)) % len(order)
            pilot = order[indices]
        else:
            ids = train[torch.randperm(len(train),generator=rng)[:args.batch+pilot_size]]
            main, pilot = ids[:args.batch], ids[args.batch:]
        model.train()
        model.zero_grad()
        logits = model(images(data[0][main]))
        loss = F.cross_entropy(logits,data[1][main])
        loss.backward()
        grad = torch.cat([p.grad.flatten() for p in params.values()])
        if args.epochs:
            search.adam_lr = .003 * .3**(int(epoch>=args.epochs//2)+int(epoch>=3*args.epochs//4))
        if mode not in ('adam','path', 'forecast'):
            x,y = images(data[0][pilot]), data[1][pilot]

        def measure_unlocked(offset, with_gradient):
            nonlocal calls, backwards
            calls += 1
            backwards += int(with_gradient)
            with torch.set_grad_enabled(with_gradient):
                offset = offset.detach().requires_grad_(with_gradient)
                weights = {k:p.detach()+v.view_as(p) for (k,p),v in zip(params.items(),offset.split(sizes))}
                buffers = {k:v.clone() for k,v in model.named_buffers()}
                size = args.pilot if mode=='hybrid' and not with_gradient else len(y)
                score = F.cross_entropy(functional_call(model,(weights,buffers),(x[:size],)),y[:size])
                slope = torch.autograd.grad(score,offset)[0] if with_gradient else None
            return score.item(), slope

        # functional_call temporarily swaps module state and needs exclusive access.
        probe_lock = Lock()
        def measure(offset, with_gradient):
            with probe_lock:
                return measure_unlocked(offset, with_gradient)

        def batch_measure(offsets):
            nonlocal calls
            calls += len(offsets)
            size = args.pilot if mode=='hybrid' else len(y)
            return leaf_losses(model,offsets,x[:size],y[:size]).tolist()

        if mode == 'adam':
            adam_stats = moments(adam_stats,grad)
            move = native_move(adam_stats,True,search.adam_lr)
        elif mode == 'path':
            move = baseline.step(grad, loss.item())
        else:
            move = search.step(grad,loss.item(),measure,mode,args.execution,
                               batch_measure if args.lockstep else None)
        if not torch.isfinite(move).all():
            raise FloatingPointError(f'nonfinite {mode} move at update {step+1}')
        with torch.no_grad():
            for p,d in zip(params.values(),move.split(sizes)):
                p.add_(d.view_as(p))
        elapsed = time.monotonic()-start
        stamp = datetime.now(timezone.utc).isoformat(timespec='milliseconds')
        acc = (logits.argmax(1)==data[1][main]).float().mean().item()
        print(f'{mode} timestamp={stamp} seconds={elapsed:.3f} epoch={epoch+1} batch={batch+1} '
              f'step={step+1} loss={loss.item():.5f} accuracy={acc:.5f} move={move.norm():.4f} '
              f'pilot_forwards={calls}', getattr(search, 'step_metrics', ''), flush=True)
        timed_out = args.seconds and elapsed >= args.seconds
        if step+1 == steps or timed_out or (args.epochs and batch+1 == batches_per_epoch):
            validation_start = time.monotonic()
            vl,va = evaluate(model,data,valid)
            validation_seconds += time.monotonic()-validation_start
            elapsed = time.monotonic()-start
            stamp = datetime.now(timezone.utc).isoformat(timespec='milliseconds')
            print(f'{mode} timestamp={stamp} epoch={epoch+1} updates={step+1} '
                  f'training_seconds={elapsed-validation_seconds:.3f} seconds={elapsed:.3f} '
                  f'val_loss={vl:.5f} val_accuracy={va:.3%} pilot_forwards={calls} '
                  f'pilot_backwards={backwards} value_examples={search.value_examples} '
                  f'value_mae={search.absolute_error/max(1,search.value_examples):.4f} '
                  f'zero_gain_mae={search.persistence_error/max(1,search.value_examples):.4f}',flush=True)
        if timed_out:
            break


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path('data/cifar-10-binary.tar.gz'))
    p.add_argument('--mode',choices=('endpoint','every','hybrid','both','path','forecast','adam'),default='endpoint')
    for name,default in [('seed',23711),('steps',20),('depth',3),('simulations',12),
                         ('batch',64),('pilot',16),('valid',5000),('threads',4)]:
        p.add_argument('--'+name,type=int,default=default)
    p.add_argument('--history-input',choices=('old','rich'),default='rich',help='state snapshots or detailed transition observations for history encoders')
    p.add_argument('--architecture',choices=('original','mlp','gru','transformer'),default='original')
    p.add_argument('--coordinate-objective',choices=('gradient','policy'),help='add three coordinate-shared neural experts')
    p.add_argument('--extra-experts',action='store_true',help='add native Adam and EMA momentum moves')
    p.add_argument('--named-actions',action='store_true',help='score all 60 action labels from one state encoding and construct only visited moves')
    p.add_argument('--batch-prepare',action='store_true',help='batch Adams and QR across lockstep traversals')
    p.add_argument('--lockstep',action='store_true', help='batch search predictions across --workers traversals')
    p.add_argument('--planner',choices=('fixed','frontier'),default='fixed')
    p.add_argument('--workers',type=int,default=1,help='parallel root branches within the CPU allocation')
    p.add_argument('--execution', choices=('first','leaf','best'), default='first')
    p.add_argument('--gradient-bias-steps', type=int, default=100, help='fade initial downhill policy bias over this many updates')
    p.add_argument('--epochs', type=int, help='train on complete shuffled passes instead of a step budget')
    p.add_argument('--seconds', type=int, default=0, help='training wall-time budget (0 uses only --steps)')
    args = p.parse_args()
    if args.mode == 'path' and args.execution != 'first':
        p.error('leaf execution requires tree search')
    if args.gradient_bias_steps < 0:
        p.error('--gradient-bias-steps must be nonnegative')
    if args.epochs is not None and (args.epochs < 1 or args.seconds):
        p.error('--epochs requires a positive epoch count and no time cutoff')
    if args.seconds < 0:
        p.error('--seconds must be nonnegative')
    if min(args.steps,args.depth,args.simulations,args.batch,args.pilot,args.valid,args.threads)<1 or args.valid>5000 or args.batch+args.pilot>45000:
        p.error('invalid training or search dimensions')
    if args.architecture!='original' and not args.named_actions:
        p.error('history encoders require --named-actions')
    if args.coordinate_objective and not args.extra_experts:
        p.error('coordinate experts extend the --extra-experts bank')
    if args.extra_experts and args.architecture=='original':
        p.error('extra experts require a history encoder')
    if args.named_actions and args.batch_prepare:
        p.error('named actions already defer move preparation until selection')
    if args.batch_prepare and not args.lockstep:
        p.error('--batch-prepare requires --lockstep')
    if args.workers < 1 or (not args.lockstep and args.workers > args.threads):
        p.error('--workers must be positive and threaded search requires one CPU thread per worker')
    torch.set_num_threads(args.threads if args.lockstep else max(1,args.threads//args.workers))
    data,_ = load_data(args.data)
    with (ThreadPoolExecutor(args.workers) if args.workers > 1 and not args.lockstep else nullcontext()) as pool:
        for mode in (('endpoint','every') if args.mode=='both' else (args.mode,)):
            run(args,data,mode,pool)
