import tensorrt as trt,shutil
B='/home/jetson/Documents/roadsight/codebase/bench/'
shutil.copy(B+'yolo26n-zoo.onnx','m.onnx'); shutil.copy(B+'yolo26n-zoo.cache','m.cache')
def build(name,int8,fp16,sig):
    lg=trt.Logger(trt.Logger.ERROR); b=trt.Builder(lg); c=b.create_builder_config(); n=b.create_network(0)
    p=trt.OnnxParser(n,lg); assert p.parse_from_file('m.onnx')
    c.profiling_verbosity=trt.ProfilingVerbosity.DETAILED
    if fp16: c.set_flag(trt.BuilderFlag.FP16)
    if int8:
        c.set_flag(trt.BuilderFlag.INT8)
        class K(trt.IInt8Calibrator):
            def __init__(s): trt.IInt8Calibrator.__init__(s)
            def get_algorithm(s): return trt.CalibrationAlgoType.MINMAX_CALIBRATION
            def get_batch_size(s): return 1
            def get_batch(s,names): return None
            def read_calibration_cache(s): return open('m.cache','rb').read()
            def write_calibration_cache(s,x): pass
        c.int8_calibrator=k=K()
    k=0
    if sig:
        for i in range(n.num_layers):
            l=n.get_layer(i)
            if l.type==trt.LayerType.ACTIVATION and 'sigmoid' in l.name.lower(): l.precision={'fp32':trt.float32,'fp16':trt.float16}[sig]; k+=1
    e=b.build_serialized_network(n,c); open(name+'.engine','wb').write(e); print(name,'sigmoids constrained',k,flush=True)
build('fp16',0,1,None)
build('int8_asexported',1,0,'fp32')  # in the measured run this engine came from the benchmark itself
build('int8_nosig',1,0,None)
