"""Optional OpenCL sensing and reactive-policy evaluation for training batches."""
from __future__ import annotations

_INSTALL = "Install GPU support with: .venv\\Scripts\\python -m pip install -e .[gpu]"
_STATE = None
_KERNEL_OBJECT = None


def _opencl():
    global _STATE
    if _STATE is not None:
        return _STATE, _STATE[5]
    try:
        import numpy as np
        import pyopencl as cl
        platforms = cl.get_platforms()
        devices = [d for p in platforms for d in p.get_devices() if d.type & cl.device_type.GPU]
        if not devices:
            return None, "No OpenCL GPU device found. " + _INSTALL
        device = next((d for d in devices if "nvidia" in (d.vendor + d.name).lower()), devices[0])
        if "cl_khr_fp64" not in device.extensions.split():
            return None, f"OpenCL GPU {device.name} does not support required fp64. {_INSTALL}"
        ctx = cl.Context([device])
        queue = cl.CommandQueue(ctx, properties=cl.command_queue_properties.PROFILING_ENABLE)
        message = f"OpenCL GPU: {device.name} ({device.vendor})"
        program = cl.Program(ctx, _KERNEL).build(options=["-cl-std=CL1.2"])
        _STATE = (np, cl, ctx, queue, device, message, program)
        return _STATE, message
    except Exception as exc:
        return None, f"OpenCL GPU unavailable ({exc}). {_INSTALL}"


def resolve_backend(requested: str) -> tuple[str, str]:
    if requested not in ("cpu", "gpu"):
        raise ValueError("requested backend must be 'cpu' or 'gpu'")
    if requested == "cpu":
        return "cpu", "CPU evaluation requested"
    state, message = _opencl()
    return ("opencl", message) if state else ("cpu", message)


_KERNEL = r"""
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
__kernel void sense_policy(__global const double *state, __global const double *angles,
 __global const int *ray_counts, __global const double *weights, __global const int *types,
 __global const double *geom, __global const int *vcounts, __global const double *verts,
 int nobs, double bx, double by, double bw, double bh, double raylen,
 __global double *actions) {
 int i=get_global_id(0); int n=ray_counts[i]; double x=state[3*i], y=state[3*i+1], h=state[3*i+2];
 double turn=weights[i*66], speed=weights[i*66+33];
 for(int r=0;r<n;r++){
   double a=h+angles[i*32+r], dx=cos(a), dy=sin(a), best=INFINITY;
   if(dx>1e-9) best=fmin(best,(bx+bw-x)/dx); else if(dx< -1e-9) best=fmin(best,(bx-x)/dx);
   if(dy>1e-9) best=fmin(best,(by+bh-y)/dy); else if(dy< -1e-9) best=fmin(best,(by-y)/dy);
   for(int o=0;o<nobs;o++){
    int t=types[o]; double d=INFINITY;
    if(t==2){ double ox=x-geom[4*o], oy=y-geom[4*o+1], b=2*(ox*dx+oy*dy), c=ox*ox+oy*oy-geom[4*o+2]*geom[4*o+2], disc=b*b-4*c; if(disc>=0){double q=sqrt(disc), u=(-b-q)/2,v=(-b+q)/2; d=u>=0?u:(v>=0?v:INFINITY);} }
    else { double xmin=geom[4*o], ymin=geom[4*o+1], xmax=geom[4*o+2], ymax=geom[4*o+3];
      if(t==1){double near=-INFINITY,far=INFINITY; double oo[2]={x,y},dd[2]={dx,dy},lo[2]={xmin,ymin},hi[2]={xmax,ymax}; for(int k=0;k<2;k++){if(fabs(dd[k])<1e-10){if(oo[k]<lo[k]||oo[k]>hi[k]) far=-INFINITY;}else{double p=(lo[k]-oo[k])/dd[k],q=(hi[k]-oo[k])/dd[k];near=fmax(near,fmin(p,q));far=fmin(far,fmax(p,q));}} if(far>=near && far>=0)d=near>=0?near:far; }
      else { int m=vcounts[o]; for(int k=0;k<m;k++){int z=(k+1)%m; double ax=verts[(o*64+k)*2], ay=verts[(o*64+k)*2+1], ex=verts[(o*64+z)*2]-ax, ey=verts[(o*64+z)*2+1]-ay, den=dx*ey-dy*ex; if(fabs(den)>1e-10){double qx=ax-x,qy=ay-y,tt=(qx*ey-qy*ex)/den,u=(qx*dy-qy*dx)/den;if(tt>=0&&u>=0&&u<=1)d=fmin(d,tt);}} }
    } best=fmin(best,d);
   }
   best=fmin(best,raylen);
   double p=clamp((raylen-best)/raylen,0.0,1.0); turn+=weights[i*66+1+r]*p; speed+=weights[i*66+34+r]*p;
 }
 actions[2*i]=tanh(turn); speed=clamp(speed,-8.0,8.0); actions[2*i+1]=60.0+150.0/(1.0+exp(-speed));
}
"""


def evaluate_batch(config, genomes, generation, family_names, codenames, parent_codes,
                   stop_event, on_result):
    """Evaluate a generation with batched GPU ray sensing/policy inference.

    CPU Episode.step remains authoritative for movement, swept collision, fuel and outcomes.
    Each result records the actual per-step GPU actions for deterministic trace replay.
    """
    state, message = _opencl()
    if state is None:
        raise RuntimeError(message)
    np, cl, ctx, queue, device, _ = state[:6]
    from .simulation import Episode, Scenario
    from .training import ReactivePolicy, result_from_episode
    n=len(genomes)
    if not n: return []
    config_map=config.map_definition; course=config_map.course; obs=course.obstacles
    typ=np.zeros(max(1,len(obs)),np.int32); geom=np.zeros((max(1,len(obs)),4),np.float64); vc=np.zeros(max(1,len(obs)),np.int32); verts=np.zeros((max(1,len(obs)),64,2),np.float64)
    from .geometry import Circle, Rect
    for j,(_,s) in enumerate(obs):
        if isinstance(s,Circle): typ[j]=2; geom[j,:3]=(s.cx,s.cy,s.radius)
        elif isinstance(s,Rect): typ[j]=1; geom[j]=(s.left,s.top,s.right,s.bottom)
        else:
            v=s.vertices; vc[j]=len(v); geom[j]=(min(x for x,y in v),min(y for x,y in v),max(x for x,y in v),max(y for x,y in v)); verts[j,:len(v)]=v
    counts=np.array([len(g.ray_angles) for g in genomes],np.int32); ang=np.zeros((n,32)); weights=np.zeros((n,66))
    for i,g in enumerate(genomes):
        rays=len(g.ray_angles); ang[i,:rays]=g.ray_angles; weights[i,0]=g.weights[0]; weights[i,1:1+rays]=g.weights[1:1+rays]; weights[i,33]=g.weights[1+rays]; weights[i,34:34+rays]=g.weights[2+rays:]
    mf=cl.mem_flags
    global _KERNEL_OBJECT
    if _KERNEL_OBJECT is None: _KERNEL_OBJECT=cl.Kernel(state[6],"sense_policy")
    kernel=_KERNEL_OBJECT
    def buf(a): return cl.Buffer(ctx,mf.READ_ONLY|mf.COPY_HOST_PTR,hostbuf=np.ascontiguousarray(a))
    b_types,b_geom,b_vc,b_verts=map(buf,(typ,geom,vc,verts))
    episodes=[Episode(Scenario.SCRIPTED,policy=ReactivePolicy(g,config.sensor_config),fuel_config=config.fuel_config,map_definition=config_map,sensor_config=config.sensor_config,step_limit=config.step_limit) for g in genomes]
    traces=[[] for _ in genomes]; active=list(range(n)); completed={}
    while active:
        if stop_event is not None and stop_event.is_set(): break
        # Keep compact active batch; population usually remains large early in training.
        st=np.array([(episodes[i].position[0],episodes[i].position[1],episodes[i].heading) for i in active],np.float64)
        ac=len(active); bs=cl.Buffer(ctx,mf.READ_ONLY|mf.COPY_HOST_PTR,hostbuf=st); bo=cl.Buffer(ctx,mf.WRITE_ONLY,ac*2*8)
        ba,bc,bw=map(buf,(ang[active],counts[active],weights[active]))
        kernel(queue,(ac,),None,bs,ba,bc,bw,b_types,b_geom,b_vc,b_verts,np.int32(len(obs)),np.float64(course.bounds.x),np.float64(course.bounds.y),np.float64(course.bounds.width),np.float64(course.bounds.height),np.float64(config.sensor_config.ray_length),bo)
        acts=np.empty((ac,2),np.float64); cl.enqueue_copy(queue,acts,bo); queue.finish()
        for k,i in enumerate(active):
            ep=episodes[i]; steering=float(acts[k,0]); speed=float(acts[k,1]); prior_steps=ep.steps
            # Override only policy action; Episode still runs its normal collision/fuel path.
            ep.policy.act=lambda readings, a=(steering,speed): a
            ep.sensors=lambda: ()
            ep.step()
            if ep.steps > prior_steps: traces[i].append((steering,speed))
            if ep.terminal and i not in completed:
                result=result_from_episode(config,ep,genomes[i],generation,i+1,family_names[i],codenames[i],parent_codes=parent_codes[i],baseline_action_seed=None,evaluation_backend="opencl",action_trace=tuple(traces[i]))
                completed[i]=result
                if on_result is not None: on_result(result)
        active=[i for i in active if not episodes[i].terminal]
    return [completed[i] for i in sorted(completed)]
