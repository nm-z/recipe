# build.jl: build.rs equivalent, two roles.
#  · Included by recipe.jl as module Recipe.BLD (sees SHARED: FL/FF/IF pack, MR, …):
#    templates(manifest::Dict, source::String) → Dict("amd:default" => IR, "amd:-f32" => …, "amd:gfx11-f16" => …,
#    "nvidia:default" => …) with the keys Rust put in RECIPE_AMD_IR / RECIPE_NV_IR. Parity: byte-identical to Rust's
#    OUT_DIR/recipe-{amd,nvidia}*.ll. No CPU target (compile_cpu and CPU_REPLACEMENTS are dropped).
#  · Run as `julia build.jl OUT`: packages the single executable OUT/recipe (PackageCompiler app + launcher.c payload).

# ---- LLVM templates. Keep the operation order and the bit patterns used in build.rs. ----
const PARALLEL = """declare i32 @llvm.amdgcn.workgroup.id.x()
declare i32 @recipe.workgroup.size.x()
define internal i32 @global_id() #1 { entry:
%lane = call i32 @llvm.amdgcn.workitem.id.x() %group = call i32 @llvm.amdgcn.workgroup.id.x()
%width = call i32 @recipe.workgroup.size.x() %base = mul i32 %group, %width %id = add i32 %base, %lane ret i32 %id }
@RECIPE_GRID_BARRIER@"""
const AMD_BARRIER = """declare void @__ockl_grid_sync()
define internal void @grid_barrier(i32 %threads) #1 { entry: call void @__ockl_grid_sync() ret void }"""
const NV_BARRIER = """@grid.count = internal addrspace(1) global i32 0, align 4
@grid.phase = internal addrspace(1) global i32 0, align 4
define internal void @grid_barrier(i32 %threads) #1 { entry:
call void @llvm.amdgcn.s.barrier() %lane = call i32 @llvm.amdgcn.workitem.id.x()
%leader = icmp eq i32 %lane, 0 br i1 %leader, label %arrive, label %joined arrive:
%width = call i32 @recipe.workgroup.size.x() %groups = udiv i32 %threads, %width
%phase = load atomic i32, ptr addrspace(1) @grid.phase monotonic, align 4
fence release
%prior = atomicrmw add ptr addrspace(1) @grid.count, i32 1 monotonic %limit = sub i32 %groups, 1
%last = icmp eq i32 %prior, %limit br i1 %last, label %release, label %wait release:
fence acquire
store atomic i32 0, ptr addrspace(1) @grid.count monotonic, align 4 %next = xor i32 %phase, 1
fence release
store atomic i32 %next, ptr addrspace(1) @grid.phase monotonic, align 4 br label %joined wait:
%seen = load atomic i32, ptr addrspace(1) @grid.phase monotonic, align 4 %ready = icmp ne i32 %seen, %phase
br i1 %ready, label %waited, label %wait waited:
fence acquire br label %joined joined: call void @llvm.amdgcn.s.barrier() ret void }"""
const AMD_WIDTH = """declare ptr addrspace(4) @llvm.amdgcn.dispatch.ptr()
define internal i32 @recipe.workgroup.size.x() #1 { entry: %args = call ptr addrspace(4) @llvm.amdgcn.dispatch.ptr()
%address = getelementptr i8, ptr addrspace(4) %args, i32 4 %value = load i16, ptr addrspace(4) %address, align 2
%width = zext i16 %value to i32 ret i32 %width }"""
const WIDTH = "declare i32 @recipe.workgroup.size.x()"
function parallel(src, amd)
	s = replace(src, "call i32 @llvm.amdgcn.workitem.id.x()"=>"call i32 @global_id()",
		"call void @llvm.amdgcn.s.barrier()"=>"call void @grid_barrier(i32 %threads)")
	i = last(something(findfirst(r"target triple[^\n]*\n", s)))
	p = replace(PARALLEL, WIDTH=>(amd ? AMD_WIDTH : WIDTH), "@RECIPE_GRID_BARRIER@"=>(amd ? AMD_BARRIER : NV_BARRIER))
	s = replace(s[1:i] * p * "\n" * s[i+1:end], "recipe.local.id.x"=>"llvm.amdgcn.workitem.id.x",
		"recipe.group.id.x"=>"llvm.amdgcn.workgroup.id.x", "recipe.local.barrier"=>"llvm.amdgcn.s.barrier")
	amd && return s
	replace(s, "amdgcn-amd-amdhsa"=>"nvptx64-nvidia-cuda",
		"llvm.amdgcn.workitem.id.x"=>"llvm.nvvm.read.ptx.sreg.tid.x", "llvm.amdgcn.workgroup.id.x"=>"llvm.nvvm.read.ptx.sreg.ctaid.x",
		"recipe.workgroup.size.x"=>"llvm.nvvm.read.ptx.sreg.ntid.x", "llvm.amdgcn.s.barrier"=>"llvm.nvvm.barrier0",
		"attributes #0 = { nounwind \"amdgpu-flat-work-group-size\"=\"RECIPE_WORKGROUP_SIZE,RECIPE_WORKGROUP_SIZE\" }"=>"attributes #0 = { nounwind }",
		", addrspace(5)"=>"", " addrspace(5)"=>"")
end
const MATH_NAMES = ("recipe.math.exp","recipe.math.tanh","recipe.math.cos","recipe.math.sin","recipe.math.log")
hx(n, digits=16) = uppercase(string(n; base=16, pad=digits))
constval(x) = "0x" * hx(reinterpret(UInt64, Float64(x)))
lit(arithmetic, v) = constval(arithmetic == "double" ? v : Float32(v))
intr(t) = t == "double" ? "f64" : t == "half" ? "f16" : "f32"
function horner(prefix, variable, coeff, arithmetic="double")
	intrinsic = intr(arithmetic)
	current = lit(arithmetic, last(coeff))
	o = IOBuffer()
	for step in 0:length(coeff)-2
		v = lit(arithmetic, coeff[end-1-step])
		print(o, """%$(prefix).$(step) = call $(arithmetic) @llvm.fma.$(intrinsic)($(arithmetic) $(current), $(arithmetic) $(variable), $(arithmetic) $(v))
""")
		current = "%$prefix.$step"
	end
	String(take!(o)), current
end
function terms(start, step, stop; alternate=false)
	f = 1.0
	v = Float64[]
	for i in 1:stop
		f *= i
		if i >= start && (i-start) % step == 0
			push!(v, (alternate && iseven(length(v)) ? -1.0 : 1.0) / f)
		end
	end
	v
end
const LN2_HI = reinterpret(Float64,0x3FE62E42FEE00000)
const LN2_LO = 1.90821492927058770002e-10
function exponential(arithmetic, name, bias, maximum, shift, high, low, degree)
	intrinsic = intr(arithmetic)
	integer = arithmetic == "double" ? "i64" : "i32"
	stored = arithmetic == "double" ? "%stored = zext i32 %clamped to i64\n" : "%stored = add i32 %clamped, 0\n"
	L(v) = lit(arithmetic, v)
	infinity = L(Inf)
	polynomial, value = horner("exp.poly", "%r", terms(1,1,degree), arithmetic)
	"""define internal $(arithmetic) @$(name).pow2(i32 %k) #1 {
entry:
%biased = add i32 %k, $(bias)
%low = icmp slt i32 %biased, 0
%floor = select i1 %low, i32 0, i32 %biased
%high = icmp sgt i32 %floor, $(maximum)
%clamped = select i1 %high, i32 $(maximum), i32 %floor
$(stored)%bits = shl $(integer) %stored, $(shift)
%result = bitcast $(integer) %bits to $(arithmetic)
ret $(arithmetic) %result
}
define internal $(arithmetic) @$(name).scale($(arithmetic) %value, i32 %k) #1 {
entry:
%half = ashr i32 %k, 1
%rest = sub i32 %k, %half
%first = call $(arithmetic) @$(name).pow2(i32 %half)
%second = call $(arithmetic) @$(name).pow2(i32 %rest)
%scaled = fmul $(arithmetic) %value, %first
%result = fmul $(arithmetic) %scaled, %second
ret $(arithmetic) %result
}
define internal $(arithmetic) @$(name)($(arithmetic) %x) #1 {
entry:
%unordered = fcmp uno $(arithmetic) %x, %x
br i1 %unordered, label %quiet, label %high.test
quiet:
ret $(arithmetic) %x
high.test:
%high = fcmp ogt $(arithmetic) %x, $(L(high))
br i1 %high, label %overflow, label %low.test
overflow:
ret $(arithmetic) $(infinity)
low.test:
%low = fcmp olt $(arithmetic) %x, $(L(low))
br i1 %low, label %underflow, label %reduce
underflow:
ret $(arithmetic) 0.0
reduce:
%scaled = fmul $(arithmetic) %x, $(L(1.4426950408889634))
%shifted = fadd $(arithmetic) %scaled, $(L(0.5))
%kf = call $(arithmetic) @llvm.floor.$(intrinsic)($(arithmetic) %shifted)
%k = fptosi $(arithmetic) %kf to i32
%upper = fmul $(arithmetic) %kf, $(L(LN2_HI))
%partial = fsub $(arithmetic) %x, %upper
%lower = fmul $(arithmetic) %kf, $(L(LN2_LO))
%r = fsub $(arithmetic) %partial, %lower
$(polynomial)%body = fmul $(arithmetic) %r, $(value)
%expanded = fadd $(arithmetic) $(L(1.0)), %body
%result = call $(arithmetic) @$(name).scale($(arithmetic) %expanded, i32 %k)
ret $(arithmetic) %result
}
"""
end
function math_block(arithmetic)
	o = IOBuffer()
	if arithmetic != "double"
		print(o, "declare double @llvm.floor.f64(double) declare double @llvm.fabs.f64(double)\n")
	end
	infinity, negative_infinity, quiet = constval.((Inf,-Inf,NaN))
	print(o, exponential("double","recipe.math.exp.wide",1023,2046,52,709.782712893383973096,-745.133219101941108420,13))
	if arithmetic != "double"
		print(o, exponential(arithmetic,"recipe.math.exp.narrow",127,254,23,88.72283905206835,-103.972084045410,8))
	end
	expm1, expm1_value = horner("expm1.poly", "%x", terms(1,1,16))
	print(o, """define internal double @recipe.math.expm1(double %x) #1 {
entry:
%absolute = call double @llvm.fabs.f64(double %x)
%small = fcmp olt double %absolute, $(constval(0.35))
br i1 %small, label %series, label %general
series:
$(expm1)%result = fmul double %x, $(expm1_value)
ret double %result
general:
%value = call double @recipe.math.exp.wide(double %x)
%shifted = fsub double %value, 1.0
ret double %shifted
}
""", """define internal double @recipe.math.tanh.wide(double %x) #1 {
entry:
%unordered = fcmp uno double %x, %x
br i1 %unordered, label %quiet, label %range
quiet:
ret double %x
range:
%absolute = call double @llvm.fabs.f64(double %x)
%saturated = fcmp oge double %absolute, $(constval(20.0))
br i1 %saturated, label %unit, label %compute
unit:
%negative = fcmp olt double %x, 0.0
%signed = select i1 %negative, double -1.0, double 1.0
ret double %signed
compute:
%doubled = fmul double %x, 2.0
%u = call double @recipe.math.expm1(double %doubled)
%denominator = fadd double %u, 2.0
%result = fdiv double %u, %denominator
ret double %result
}
""")
	logarithm, logarithm_value = horner("log.poly", "%z", [1.0 / (2i+1) for i in 0:11])
	print(o, """define internal double @recipe.math.log.wide(double %x) #1 {
entry:
%unordered = fcmp uno double %x, %x
br i1 %unordered, label %quiet, label %sign.test
quiet:
ret double %x
sign.test:
%negative = fcmp olt double %x, 0.0
br i1 %negative, label %invalid, label %zero.test
invalid:
ret double $(quiet)
zero.test:
%zero = fcmp oeq double %x, 0.0
br i1 %zero, label %pole, label %infinite.test
pole:
ret double $(negative_infinity)
infinite.test:
%infinite = fcmp oeq double %x, $(infinity)
br i1 %infinite, label %unbounded, label %normalize
unbounded:
ret double $(infinity)
normalize:
%raw = bitcast double %x to i64
%subnormal = icmp ult i64 %raw, 4503599627370496
%boosted = fmul double %x, $(constval(reinterpret(Float64,0x4350000000000000)))
%source = select i1 %subnormal, double %boosted, double %x
%correction = select i1 %subnormal, i32 -54, i32 0
%bits = bitcast double %source to i64
%field = lshr i64 %bits, 52
%narrow = trunc i64 %field to i32
%unbiased = sub i32 %narrow, 1023
%exponent = add i32 %unbiased, %correction
%fraction = and i64 %bits, 4503599627370495
%unit = or i64 %fraction, 4607182418800017408
%m = bitcast i64 %unit to double
%large = fcmp ogt double %m, $(constval(sqrt(2.0)))
%halved = fmul double %m, 0.5
%mantissa = select i1 %large, double %halved, double %m
%bump = select i1 %large, i32 1, i32 0
%e = add i32 %exponent, %bump
%ef = sitofp i32 %e to double
%numerator = fsub double %mantissa, 1.0
%denominator = fadd double %mantissa, 1.0
%s = fdiv double %numerator, %denominator
%z = fmul double %s, %s
$(logarithm)%series = fmul double %s, $(logarithm_value)
%twice = fmul double %series, 2.0
%upper = fmul double %ef, $(constval(LN2_HI))
%lower = fmul double %ef, $(constval(LN2_LO))
%tail = fadd double %twice, %lower
%result = fadd double %upper, %tail
ret double %result
}
""")
	sine, sine_value = horner("sin.poly", "%z", terms(3,2,19; alternate=true))
	cosine, cosine_value = horner("cos.poly", "%z", terms(2,2,18; alternate=true))
	print(o, """define internal double @recipe.math.trig(double %x, i32 %offset) #1 {
entry:
%unordered = fcmp uno double %x, %x
%absolute = call double @llvm.fabs.f64(double %x)
%infinite = fcmp oeq double %absolute, $(infinity)
%invalid = or i1 %unordered, %infinite
br i1 %invalid, label %undefined, label %reduce
undefined:
ret double $(quiet)
reduce:
%scaled = fmul double %x, $(constval(0.6366197723675814))
%shifted = fadd double %scaled, 0.5
%kf = call double @llvm.floor.f64(double %shifted)
%first = fmul double %kf, $(constval(reinterpret(Float64,0x3FF921FB54400000)))
%partial = fsub double %x, %first
%second = fmul double %kf, $(constval(reinterpret(Float64,0x3DD0B4611A600000)))
%closer = fsub double %partial, %second
%third = fmul double %kf, $(constval(reinterpret(Float64,0x3BA3198A2E000000)))
%r = fsub double %closer, %third
%quarter = fmul double %kf, 0.25
%whole = call double @llvm.floor.f64(double %quarter)
%rounds = fmul double %whole, 4.0
%residue = fsub double %kf, %rounds
%k = fptosi double %residue to i32
%shift = add i32 %k, %offset
%quadrant = and i32 %shift, 3
%z = fmul double %r, %r
$(sine)%sin.body = fmul double %z, $(sine_value)
%sin.scaled = fmul double %r, %sin.body
%sin = fadd double %r, %sin.scaled
$(cosine)%cos.body = fmul double %z, $(cosine_value)
%cos = fadd double 1.0, %cos.body
%parity = and i32 %quadrant, 1
%cosine = icmp eq i32 %parity, 1
%magnitude = select i1 %cosine, double %cos, double %sin
%upper = icmp uge i32 %quadrant, 2
%negated = fneg double %magnitude
%result = select i1 %upper, double %negated, double %magnitude
ret double %result
}
""", """define internal double @recipe.math.sin.wide(double %x) #1 { entry: %result = call double @recipe.math.trig(double %x, i32 0) ret double %result }
define internal double @recipe.math.cos.wide(double %x) #1 { entry: %result = call double @recipe.math.trig(double %x, i32 1) ret double %result }
""")
	for name in MATH_NAMES
		wide = "$name.wide"
		print(o, arithmetic == "double" ? """define internal double @$(name)(double %value) #1 { entry: %result = call double @$(wide)(double %value) ret double %result }
""" :
			name == "recipe.math.exp" ? """define internal $(arithmetic) @$(name)($(arithmetic) %value) #1 { entry: %result = call $(arithmetic) @recipe.math.exp.narrow($(arithmetic) %value) ret $(arithmetic) %result }
""" : """define internal $(arithmetic) @$(name)($(arithmetic) %value) #1 { entry: %wide = fpext $(arithmetic) %value to double %computed = call double @$(wide)(double %wide) %result = fptrunc double %computed to $(arithmetic) ret $(arithmetic) %result }
""")
	end
	String(take!(o))
end
function native_codec(ty, rounded)
	round = rounded ? """define internal float @recipe.round(float %value) #1 { entry: %bits = bitcast float %value to i32 %absolute = and i32 %bits, 2147483647 %special = icmp uge i32 %absolute, 2139095040 %shifted = lshr i32 %bits, 13 %least = and i32 %shifted, 1 %bias = add i32 4095, %least %biased = add i32 %bits, %bias %masked = and i32 %biased, -8192 %encoded = select i1 %special, i32 %bits, i32 %masked %result = bitcast i32 %encoded to float ret float %result }
""" : ""
	conversion = rounded ? "%result = call $ty @recipe.round($ty %value)" : "ret $ty %value"
	returned = rounded ? "ret $ty %result" : ""
	"""$(round)define internal $(ty) @recipe.decode($(ty) %value) #1 { entry: $(conversion) $(returned) }
define internal $(ty) @recipe.encode($(ty) %value) #1 { entry: $(conversion) $(returned) }
"""
end
function operations(prefix, value, arithmetic, encoded, declare)
	intrinsic = intr(arithmetic)
	o = IOBuffer()
	for name in ("add","sub","mul","div")
		operation = "f$name"
		print(o, encoded ? """define internal $(value) @$(prefix).$(name)($(value) %left, $(value) %right) #1 { entry: %left.wide = call $(arithmetic) @recipe.decode($(value) %left) %right.wide = call $(arithmetic) @recipe.decode($(value) %right) %wide = $(operation) $(arithmetic) %left.wide, %right.wide %result = call $(value) @recipe.encode($(arithmetic) %wide) ret $(value) %result }
""" :
			"""define internal $(value) @$(prefix).$(name)($(value) %left, $(value) %right) #1 { entry: %result = $(operation) $(value) %left, %right ret $(value) %result }
""")
	end
	print(o, encoded ? """define internal $(value) @$(prefix).madd($(value) %sum, $(value) %left, $(value) %right) #1 { entry: %sum.wide = call $(arithmetic) @recipe.decode($(value) %sum) %left.wide = call $(arithmetic) @recipe.decode($(value) %left) %right.wide = call $(arithmetic) @recipe.decode($(value) %right) %wide = call $(arithmetic) @llvm.fma.$(intrinsic)($(arithmetic) %left.wide, $(arithmetic) %right.wide, $(arithmetic) %sum.wide) %result = call $(value) @recipe.encode($(arithmetic) %wide) ret $(value) %result }
""" :
			"""define internal $(value) @$(prefix).madd($(value) %sum, $(value) %left, $(value) %right) #1 { entry: %result = call $(value) @llvm.fma.$(intrinsic)($(value) %left, $(value) %right, $(value) %sum) ret $(value) %result }
""")
	if value in ("half", "float", "double")
		let intrinsic = intr(value)
			declare && print(o, """declare <RECIPE_REGISTER_M x $(value)> @llvm.fma.vRECIPE_REGISTER_M$(intrinsic)(<RECIPE_REGISTER_M x $(value)>, <RECIPE_REGISTER_M x $(value)>, <RECIPE_REGISTER_M x $(value)>)
""")
			print(o, """define internal <RECIPE_REGISTER_M x $(value)> @$(prefix).madd.vector(<RECIPE_REGISTER_M x $(value)> %sum, <RECIPE_REGISTER_M x $(value)> %left, <RECIPE_REGISTER_M x $(value)> %right) #1 {
entry:
%result = call <RECIPE_REGISTER_M x $(value)> @llvm.fma.vRECIPE_REGISTER_M$(intrinsic)(<RECIPE_REGISTER_M x $(value)> %left, <RECIPE_REGISTER_M x $(value)> %right, <RECIPE_REGISTER_M x $(value)> %sum)
ret <RECIPE_REGISTER_M x $(value)> %result
}
""")
		end
	else
		print(o, """define internal <RECIPE_REGISTER_M x $(value)> @$(prefix).madd.vector(<RECIPE_REGISTER_M x $(value)> %sum, <RECIPE_REGISTER_M x $(value)> %left, <RECIPE_REGISTER_M x $(value)> %right) #1 {
entry:
br label %loop
loop:
%p = phi i32 [ 0, %entry ], [ %p.next, %step ]
%result = phi <RECIPE_REGISTER_M x $(value)> [ poison, %entry ], [ %next, %step ]
%more = icmp ult i32 %p, RECIPE_REGISTER_M
br i1 %more, label %step, label %done
step:
%sum.value = extractelement <RECIPE_REGISTER_M x $(value)> %sum, i32 %p
%left.value = extractelement <RECIPE_REGISTER_M x $(value)> %left, i32 %p
%right.value = extractelement <RECIPE_REGISTER_M x $(value)> %right, i32 %p
%value = call $(value) @$(prefix).madd($(value) %sum.value, $(value) %left.value, $(value) %right.value)
%next = insertelement <RECIPE_REGISTER_M x $(value)> %result, $(value) %value, i32 %p
%p.next = add i32 %p, 1
br label %loop
done:
ret <RECIPE_REGISTER_M x $(value)> %result
}
""")
	end
	print(o, encoded ? """define internal $(value) @$(prefix).neg($(value) %value) #1 { entry: %wide = call $(arithmetic) @recipe.decode($(value) %value) %negative = fneg $(arithmetic) %wide %result = call $(value) @recipe.encode($(arithmetic) %negative) ret $(value) %result }
""" :
			"""define internal $(value) @$(prefix).neg($(value) %value) #1 { entry: %result = fneg $(value) %value ret $(value) %result }
""")
	for predicate in ("oeq", "oge", "ogt", "ole", "olt", "one", "ord")
		print(o, encoded ? """define internal i1 @$(prefix).$(predicate)($(value) %left, $(value) %right) #1 { entry: %left.wide = call $(arithmetic) @recipe.decode($(value) %left) %right.wide = call $(arithmetic) @recipe.decode($(value) %right) %result = fcmp $(predicate) $(arithmetic) %left.wide, %right.wide ret i1 %result }
""" :
			"""define internal i1 @$(prefix).$(predicate)($(value) %left, $(value) %right) #1 { entry: %result = fcmp $(predicate) $(value) %left, %right ret i1 %result }
""")
	end
	for (name, operation) in (("from.u1","uitofp i1"), ("from.u32","uitofp i32"), ("from.s32","sitofp i32"))
		source = name == "from.u1" ? "i1" : "i32"
		print(o, encoded ? """define internal $(value) @$(prefix).$(name)($(source) %value) #1 { entry: %wide = $(operation) %value to $(arithmetic) %result = call $(value) @recipe.encode($(arithmetic) %wide) ret $(value) %result }
""" :
			"""define internal $(value) @$(prefix).$(name)($(source) %value) #1 { entry: %result = $(operation) %value to $(value) ret $(value) %result }
""")
	end
	for (name, operation) in (("to.u32","fptoui"), ("to.s32","fptosi"))
		print(o, encoded ? """define internal i32 @$(prefix).$(name)($(value) %value) #1 { entry: %wide = call $(arithmetic) @recipe.decode($(value) %value) %result = $(operation) $(arithmetic) %wide to i32 ret i32 %result }
""" :
			"""define internal i32 @$(prefix).$(name)($(value) %value) #1 { entry: %result = $(operation) $(value) %value to i32 ret i32 %result }
""")
	end
	from_f32 = arithmetic == "double" ? "%wide = fpext float %value to double" : "%wide = fadd float %value, 0.0"
	from_f16 = "%wide = fpext half %value to $arithmetic"
	to_f16 = "%result = fptrunc $arithmetic %wide to half"
	for (name, source, conversion) in (("from.f32","float",from_f32), ("from.f16","half",from_f16))
		print(o, encoded ? """define internal $(value) @$(prefix).$(name)($(source) %value) #1 { entry: $(conversion) %result = call $(value) @recipe.encode($(arithmetic) %wide) ret $(value) %result }
""" :
			"""define internal $(value) @$(prefix).$(name)($(source) %value) #1 { entry: $(conversion) ret $(value) %wide }
""")
	end
	print(o, encoded ? """define internal half @$(prefix).to.f16($(value) %value) #1 { entry: %wide = call $(arithmetic) @recipe.decode($(value) %value) $(to_f16) ret half %result }
""" :
			"""define internal half @$(prefix).to.f16($(value) %value) #1 { entry: %wide = fadd $(value) %value, 0.0 $(to_f16) ret half %result }
""")
	for (name, symbol) in (("abs","llvm.fabs.$intrinsic"),("floor","llvm.floor.$intrinsic"),("sqrt","llvm.sqrt.$intrinsic"),
			("exp",MATH_NAMES[1]),("tanh",MATH_NAMES[2]),("cos",MATH_NAMES[3]),("sin",MATH_NAMES[4]),("log",MATH_NAMES[5]))
		print(o, encoded ? """define internal $(value) @$(prefix).$(name)($(value) %value) #1 { entry: %wide = call $(arithmetic) @recipe.decode($(value) %value) %computed = call $(arithmetic) @$(symbol)($(arithmetic) %wide) %result = call $(value) @recipe.encode($(arithmetic) %computed) ret $(value) %result }
""" :
			"""define internal $(value) @$(prefix).$(name)($(value) %value) #1 { entry: %result = call $(value) @$(symbol)($(value) %value) ret $(value) %result }
""")
	end
	print(o, """define internal $(value) @$(prefix).sigmoid($(value) %value) #1 { entry: %negative = call $(value) @$(prefix).neg($(value) %value) %exponential = call $(value) @$(prefix).exp($(value) %negative) %one = call $(value) @$(prefix).from.u1(i1 true) %denominator = call $(value) @$(prefix).add($(value) %exponential, $(value) %one) %result = call $(value) @$(prefix).div($(value) %one, $(value) %denominator) ret $(value) %result }
""")
	String(take!(o))
end
function numeric(value, arithmetic, codec)
	intrinsic = intr(arithmetic)
	pre = startswith(codec,"; NUMERIC BEGIN") ? codec * "\n" : """; NUMERIC BEGIN
declare $(arithmetic) @llvm.sqrt.$(intrinsic)($(arithmetic)) declare $(arithmetic) @llvm.fabs.$(intrinsic)($(arithmetic)) declare $(arithmetic) @llvm.floor.$(intrinsic)($(arithmetic))
$(codec)
"""
	set = occursin("@recipe.set.format",codec) ? "" : "define internal void @recipe.set.format(i32 %exp, i32 %man) #1 { entry: ret void }\n"
	string(pre, "\ndeclare $arithmetic @llvm.fma.$intrinsic($arithmetic, $arithmetic, $arithmetic)\n",
		math_block(arithmetic), operations("recipe", value, arithmetic, true, true), set,
		operations("recipe.state", arithmetic, arithmetic, false, value != arithmetic), """define internal $(arithmetic) @recipe.state.from.model($(value) %value) #1 { entry: %result = call $(arithmetic) @recipe.decode($(value) %value) ret $(arithmetic) %result }
define internal $(value) @recipe.model.from.state($(arithmetic) %value) #1 { entry: %result = call $(value) @recipe.encode($(arithmetic) %value) ret $(value) %result }
; NUMERIC END""")
end
const CUSTOM_CODEC = """; NUMERIC BEGIN
@recipe_f_exp = internal addrspace(3) global i32 undef, align 4
@recipe_f_man = internal addrspace(3) global i32 undef, align 4
declare double @llvm.sqrt.f64(double)
declare double @llvm.fabs.f64(double)
declare double @llvm.floor.f64(double)
declare i64 @llvm.ctlz.i64(i64, i1)
declare double @llvm.roundeven.f64(double)
define internal void @recipe.set.format(i32 %exp, i32 %man) #1 { entry: store atomic i32 %exp, ptr addrspace(3) @recipe_f_exp monotonic, align 4 store atomic i32 %man, ptr addrspace(3) @recipe_f_man monotonic, align 4 ret void }
define internal double @recipe.f.power(i64 %exponent) #3 { entry: %high = icmp sgt i64 %exponent, 1023 br i1 %high, label %infinity, label %low.test infinity: ret double 0x7FF0000000000000 low.test: %low = icmp slt i64 %exponent, -1074 br i1 %low, label %zero, label %finite zero: ret double 0.0 finite: %normal = icmp sge i64 %exponent, -1022 br i1 %normal, label %power.normal, label %power.subnormal power.normal: %biased = add i64 %exponent, 1023 %normal.bits = shl i64 %biased, 52 %normal.result = bitcast i64 %normal.bits to double ret double %normal.result power.subnormal: %shift = add i64 %exponent, 1074 %subnormal.bits = shl i64 1, %shift %subnormal.result = bitcast i64 %subnormal.bits to double ret double %subnormal.result }
define internal double @recipe.round(double %value) #3 { entry: %source = bitcast double %value to i64 %sign.source = lshr i64 %source, 63 %absolute.bits = and i64 %source, 9223372036854775807 %absolute = bitcast i64 %absolute.bits to double %exp.word = load atomic i32, ptr addrspace(3) @recipe_f_exp monotonic, align 4 %man.word = load atomic i32, ptr addrspace(3) @recipe_f_man monotonic, align 4 %exp = zext i32 %exp.word to i64 %man = zext i32 %man.word to i64 %total = add i64 %exp, %man %sign = shl i64 %sign.source, %total %exp.shift = sub i64 %exp, 1 %bias.one = shl i64 1, %exp.shift %bias = sub i64 %bias.one, 1 %exponent.one = shl i64 1, %exp %exponent.limit = sub i64 %exponent.one, 1 %mantissa.limit = shl i64 1, %man %nan = fcmp uno double %value, %value br i1 %nan, label %encode.nan, label %infinite.test encode.nan: %quiet.shift = sub i64 %man, 1 %quiet = shl i64 1, %quiet.shift %special.exponent = shl i64 %exponent.limit, %man %nan.base = or i64 %sign, %special.exponent %nan.bits = or i64 %nan.base, %quiet %nan.result = call double @recipe.f.decode(i64 %nan.bits) ret double %nan.result infinite.test: %infinite = fcmp oeq double %absolute, 0x7FF0000000000000 br i1 %infinite, label %encode.infinity, label %zero.test encode.infinity: %infinity.exponent = shl i64 %exponent.limit, %man %infinity.bits = or i64 %sign, %infinity.exponent %infinity.result = call double @recipe.f.decode(i64 %infinity.bits) ret double %infinity.result zero.test: %zero = fcmp oeq double %absolute, 0.0 br i1 %zero, label %encode.zero, label %finite encode.zero: %zero.bits = shl i64 %sign.source, 63 %zero.result = bitcast i64 %zero.bits to double ret double %zero.result finite: %minimum = sub i64 1, %bias %source.exponent.shifted = lshr i64 %absolute.bits, 52 %source.exponent = and i64 %source.exponent.shifted, 2047 %source.mantissa = and i64 %absolute.bits, 4503599627370495 %source.normal = icmp ne i64 %source.exponent, 0 br i1 %source.normal, label %source.normal.exponent, label %source.subnormal.exponent source.normal.exponent: %normal.unbiased = sub i64 %source.exponent, 1023 br label %source.exponent.ready source.subnormal.exponent: %leading.zeros = call i64 @llvm.ctlz.i64(i64 %source.mantissa, i1 false) %highest = sub i64 63, %leading.zeros %subnormal.unbiased = sub i64 %highest, 1074 br label %source.exponent.ready source.exponent.ready: %unbiased = phi i64 [ %normal.unbiased, %source.normal.exponent ], [ %subnormal.unbiased, %source.subnormal.exponent ] %subnormal = icmp slt i64 %unbiased, %minimum br i1 %subnormal, label %encode.subnormal, label %encode.normal encode.subnormal: %minimum.power = call double @recipe.f.power(i64 %minimum) %subnormal.ratio = fdiv double %absolute, %minimum.power %subnormal.scaled = uitofp i64 %mantissa.limit to double %subnormal.value = fmul double %subnormal.ratio, %subnormal.scaled %subnormal.rounded = call double @llvm.roundeven.f64(double %subnormal.value) %subnormal.mantissa = fptoui double %subnormal.rounded to i64 %subnormal.carry = icmp eq i64 %subnormal.mantissa, %mantissa.limit %subnormal.encoded = select i1 %subnormal.carry, i64 %mantissa.limit, i64 %subnormal.mantissa %subnormal.bits = or i64 %sign, %subnormal.encoded %subnormal.result = call double @recipe.f.decode(i64 %subnormal.bits) ret double %subnormal.result encode.normal: %power = call double @recipe.f.power(i64 %unbiased) %ratio = fdiv double %absolute, %power %fraction = fsub double %ratio, 1.0 %mantissa.scale = uitofp i64 %mantissa.limit to double %mantissa.value = fmul double %fraction, %mantissa.scale %mantissa.rounded = call double @llvm.roundeven.f64(double %mantissa.value) %mantissa.initial = fptoui double %mantissa.rounded to i64 %carry = icmp eq i64 %mantissa.initial, %mantissa.limit %carry.value = zext i1 %carry to i64 %final.unbiased = add i64 %unbiased, %carry.value %mantissa = select i1 %carry, i64 0, i64 %mantissa.initial %stored = add i64 %final.unbiased, %bias %overflow = icmp sge i64 %stored, %exponent.limit br i1 %overflow, label %encode.infinity, label %pack pack: %stored.bits = shl i64 %stored, %man %normal.base = or i64 %sign, %stored.bits %normal.bits = or i64 %normal.base, %mantissa %normal.result = call double @recipe.f.decode(i64 %normal.bits) ret double %normal.result }
define internal double @recipe.f.decode(i64 %bits) #3 { entry: %exp.word = load atomic i32, ptr addrspace(3) @recipe_f_exp monotonic, align 4 %man.word = load atomic i32, ptr addrspace(3) @recipe_f_man monotonic, align 4 %exp = zext i32 %exp.word to i64 %man = zext i32 %man.word to i64 %total = add i64 %exp, %man %negative.bit = lshr i64 %bits, %total %negative = icmp ne i64 %negative.bit, 0 %exp.one = shl i64 1, %exp %exp.limit = sub i64 %exp.one, 1 %man.limit = shl i64 1, %man %shifted = lshr i64 %bits, %man %exponent = and i64 %shifted, %exp.limit %man.mask = sub i64 %man.limit, 1 %mantissa = and i64 %bits, %man.mask %special = icmp eq i64 %exponent, %exp.limit br i1 %special, label %decode.special, label %finite decode.special: %infinity = icmp eq i64 %mantissa, 0 %special.value = select i1 %infinity, double 0x7FF0000000000000, double 0x7FF8000000000000 br label %signed finite: %zero.exp = icmp eq i64 %exponent, 0 br i1 %zero.exp, label %decode.subnormal, label %decode.normal decode.subnormal: %zero.man = icmp eq i64 %mantissa, 0 br i1 %zero.man, label %decode.zero, label %subnormal decode.zero: br label %signed subnormal: %bias.shift = sub i64 %exp, 1 %bias.one = shl i64 1, %bias.shift %bias = sub i64 %bias.one, 1 %subnormal.exponent = sub i64 1, %bias %subnormal.power = call double @recipe.f.power(i64 %subnormal.exponent) %subnormal.man = uitofp i64 %mantissa to double %subnormal.limit = uitofp i64 %man.limit to double %subnormal.fraction = fdiv double %subnormal.man, %subnormal.limit %subnormal.value = fmul double %subnormal.power, %subnormal.fraction br label %signed decode.normal: %normal.bias.shift = sub i64 %exp, 1 %normal.bias.one = shl i64 1, %normal.bias.shift %normal.bias = sub i64 %normal.bias.one, 1 %normal.exponent = sub i64 %exponent, %normal.bias %normal.power = call double @recipe.f.power(i64 %normal.exponent) %normal.man = uitofp i64 %mantissa to double %normal.limit = uitofp i64 %man.limit to double %normal.fraction = fdiv double %normal.man, %normal.limit %normal.significand = fadd double 1.0, %normal.fraction %normal.value = fmul double %normal.power, %normal.significand br label %signed signed: %magnitude = phi double [ %special.value, %decode.special ], [ 0.0, %decode.zero ], [ %subnormal.value, %subnormal ], [ %normal.value, %decode.normal ] %negated = fneg double %magnitude %result = select i1 %negative, double %negated, double %magnitude ret double %result }
""" * """define internal double @recipe.decode(double %value) #1 { entry: %result = call double @recipe.round(double %value) ret double %result }
define internal double @recipe.encode(double %value) #1 { entry: %result = call double @recipe.round(double %value) ret double %result }
"""
const F8_CODEC = """define internal float @recipe.decode(i8 %value) #1 { entry: %wide = zext i8 %value to i32 %sign = and i32 %wide, 128 %exponent.shifted = lshr i32 %wide, 2 %exponent = and i32 %exponent.shifted, 31 %mantissa = and i32 %wide, 3 %zero.exponent = icmp eq i32 %exponent, 0 br i1 %zero.exponent, label %subnormal, label %nonzero subnormal: %mantissa.float = uitofp i32 %mantissa to float %negative = icmp ne i32 %sign, 0 %subnormal.value = select i1 %negative, float 0xBEF0000000000000, float 0x3EF0000000000000 %scaled = fmul float %mantissa.float, %subnormal.value ret float %scaled nonzero: %special = icmp eq i32 %exponent, 31 %biased.exponent = add i32 %exponent, 112 %float.exponent = select i1 %special, i32 255, i32 %biased.exponent %float.sign = shl i32 %sign, 24 %float.exponent.bits = shl i32 %float.exponent, 23 %float.mantissa = shl i32 %mantissa, 21 %signed = or i32 %float.sign, %float.exponent.bits %bits = or i32 %signed, %float.mantissa %result = bitcast i32 %bits to float ret float %result }
define internal i8 @recipe.encode(float %value) #1 { entry: %bits = bitcast float %value to i32 %sign.shifted = lshr i32 %bits, 24 %sign = and i32 %sign.shifted, 128 %absolute = and i32 %bits, 2147483647 %exponent.shifted = lshr i32 %absolute, 23 %exponent = and i32 %exponent.shifted, 255 %mantissa = and i32 %absolute, 8388607 %special = icmp eq i32 %exponent, 255 br i1 %special, label %encode.special, label %finite encode.special: %nan = icmp ne i32 %mantissa, 0 %special.mantissa = select i1 %nan, i32 2, i32 0 %special.base = or i32 %sign, 124 %special.bits = or i32 %special.base, %special.mantissa %special.result = trunc i32 %special.bits to i8 ret i8 %special.result finite: %zero = icmp eq i32 %exponent, 0 br i1 %zero, label %encode.zero, label %range encode.zero: %zero.result = trunc i32 %sign to i8 ret i8 %zero.result range: %unbiased = sub i32 %exponent, 127 %overflow = icmp sgt i32 %unbiased, 15 br i1 %overflow, label %encode.infinity, label %normal.test encode.infinity: %infinity.bits = or i32 %sign, 124 %infinity.result = trunc i32 %infinity.bits to i8 ret i8 %infinity.result normal.test: %normal = icmp sge i32 %unbiased, -14 br i1 %normal, label %encode.normal, label %subnormal.test encode.normal: %stored = add i32 %unbiased, 15 %top = lshr i32 %mantissa, 21 %remainder = and i32 %mantissa, 2097151 %above = icmp ugt i32 %remainder, 1048576 %tie = icmp eq i32 %remainder, 1048576 %odd.bit = and i32 %top, 1 %odd = icmp ne i32 %odd.bit, 0 %tie.odd = and i1 %tie, %odd %round = or i1 %above, %tie.odd %increment = zext i1 %round to i32 %rounded = add i32 %top, %increment %carry = lshr i32 %rounded, 2 %final.exponent = add i32 %stored, %carry %rounded.overflow = icmp uge i32 %final.exponent, 31 br i1 %rounded.overflow, label %encode.infinity, label %normal.pack normal.pack: %final.mantissa = and i32 %rounded, 3 %exponent.bits = shl i32 %final.exponent, 2 %normal.base = or i32 %sign, %exponent.bits %normal.bits = or i32 %normal.base, %final.mantissa %normal.result = trunc i32 %normal.bits to i8 ret i8 %normal.result subnormal.test: %too.small = icmp slt i32 %unbiased, -17 br i1 %too.small, label %encode.zero, label %encode.subnormal encode.subnormal: %significand = or i32 %mantissa, 8388608 %shift = sub i32 7, %unbiased %subnormal.top = lshr i32 %significand, %shift %one = shl i32 1, %shift %mask = sub i32 %one, 1 %subnormal.remainder = and i32 %significand, %mask %half.shift = sub i32 %shift, 1 %half = shl i32 1, %half.shift %subnormal.above = icmp ugt i32 %subnormal.remainder, %half %subnormal.tie = icmp eq i32 %subnormal.remainder, %half %subnormal.odd.bit = and i32 %subnormal.top, 1 %subnormal.odd = icmp ne i32 %subnormal.odd.bit, 0 %subnormal.tie.odd = and i1 %subnormal.tie, %subnormal.odd %subnormal.round = or i1 %subnormal.above, %subnormal.tie.odd %subnormal.increment = zext i1 %subnormal.round to i32 %subnormal.mantissa = add i32 %subnormal.top, %subnormal.increment %subnormal.bits = or i32 %sign, %subnormal.mantissa %subnormal.result = trunc i32 %subnormal.bits to i8 ret i8 %subnormal.result }"""
const BF16_CODEC = """define internal float @recipe.decode(i16 %value) #1 { entry: %wide = zext i16 %value to i32 %bits = shl i32 %wide, 16 %result = bitcast i32 %bits to float ret float %result }
define internal i16 @recipe.encode(float %value) #1 { entry: %bits = bitcast float %value to i32 %absolute = and i32 %bits, 2147483647 %special = icmp uge i32 %absolute, 2139095040 %upper = lshr i32 %bits, 16 %mantissa = and i32 %absolute, 8388607 %nan = icmp ne i32 %mantissa, 0 %quiet = or i32 %upper, 64 %special.bits = select i1 %nan, i32 %quiet, i32 %upper %lower = and i32 %bits, 65535 %above = icmp ugt i32 %lower, 32768 %tie = icmp eq i32 %lower, 32768 %odd.bit = and i32 %upper, 1 %odd = icmp ne i32 %odd.bit, 0 %tie.odd = and i1 %tie, %odd %round = or i1 %above, %tie.odd %increment = zext i1 %round to i32 %rounded = add i32 %upper, %increment %encoded = select i1 %special, i32 %special.bits, i32 %rounded %result = trunc i32 %encoded to i16 ret i16 %result }"""
# encode clamps to the finite range first, as the integer codec does; a plain fptrunc makes every larger value infinite.
const HALF_CODEC = """define internal float @recipe.decode(half %value) #1 { entry: %result = fpext half %value to float ret float %result }
define internal half @recipe.encode(float %value) #1 { entry: %below = fcmp olt float %value, -65504.0 %above = fcmp ogt float %value, 65504.0 %lowered = select i1 %below, float -65504.0, float %value %clamped = select i1 %above, float 65504.0, float %lowered %result = fptrunc float %clamped to half ret half %result }"""
function int_codec(bits)
	mask = (1 << bits) - 1
	shift = 32 - bits
	minimum = -(1 << (bits - 1))
	maximum = -minimum - 1
	"""declare float @llvm.roundeven.f32(float)
define internal float @recipe.decode(i8 %value) #1 { entry: %wide = zext i8 %value to i32 %masked = and i32 %wide, $(mask) %shifted = shl i32 %masked, $(shift) %signed = ashr i32 %shifted, $(shift) %result = sitofp i32 %signed to float ret float %result }
define internal i8 @recipe.encode(float %value) #1 { entry: %nan = fcmp uno float %value, %value %rounded = call float @llvm.roundeven.f32(float %value) %below = fcmp olt float %rounded, $(minimum).0 %above = fcmp ogt float %rounded, $(maximum).0 %lowered = select i1 %below, float $(minimum).0, float %rounded %clamped = select i1 %above, float $(maximum).0, float %lowered %finite = select i1 %nan, float 0.0, float %clamped %integer = fptosi float %finite to i32 %masked = and i32 %integer, $(mask) %result = trunc i32 %masked to i8 ret i8 %result }"""
end
# LLVM identifiers can contain dots. Replace tokens without touching their substrings.
word(s, token, value) = replace(s, Regex("(?<![A-Za-z0-9_.])\\Q" * token * "\\E(?![A-Za-z0-9_.])") => value)
function specialize(ir, suffix, prec)
	custom = suffix == "-f"
	small = prec ∉ (FP64, FP32, TF32)
	n = bytes(prec)
	state = prec == FP64 ? "double" : "float"
	ty = !small ? state : prec == FP16 ? "half" : "i$(8n)"
	codec = custom ? CUSTOM_CODEC : !small ? native_codec(ty, prec == TF32) :
		prec == FP16 ? HALF_CODEC : prec == FP8 ? F8_CODEC : prec == BF16 ? BF16_CODEC : int_codec(Int(prec.i.bits))
	s = replace(ir, "@contraction_tile"=>"@contraction_tile"*replace(suffix,'-'=>'_'),
		"RECIPE_STATE_ALIGN"=>(state == "double" ? "8" : "4"), "RECIPE_STATE"=>state)
	if !custom
		s = replace(word(s,"double",ty), "align 8"=>"align $n")
	end
	if small
		encoded(v) = prec == FP16 ? "0xH"*hx(pack(prec,v),4) : string(pack(prec,v))
		for v in (-2.0,-1.0,0.0,0.1,0.5,1.0,2.0)
			s = word(s,string(v),encoded(v))
		end
		for h in (0x3CB0000000000000,0x3FEFFFFFFFFFFFFE,0xFFF0000000000000,0x7FF8000000000000)
			s = replace(s,"0x"*hx(h)=>encoded(reinterpret(Float64,h)))
		end
	elseif n < 8
		literal(v) = constval(unpack(prec,pack(prec,v)))
		s = replace(s, "$ty 0.1"=>"$ty "*literal(0.1))
		for h in (0x3CB0000000000000,0x3FEFFFFFFFFFFFFE)
			s = replace(s,"0x"*hx(h)=>literal(reinterpret(Float64,h)))
		end
	end
	replace(s, "@RECIPE_NUMERIC@"=>numeric(ty,state,codec))
end
function contraction(s, matrix)
	target = matrix ? "@contraction_matrix_" : "@contraction_vector_"
	for name in ("product_accumulate","a_index","b_index","output_m","output_n","store_lane")
		part = name == "product_accumulate" ? "accumulate" : name
		s = replace(s, "@contraction_$name(" => target * part * "(")
	end
	s
end
function compose(s, catalog, key)
	marker = key * " "
	i = findfirst(x -> startswith(x,marker),catalog)
	i === nothing && error("WMMA method $key is absent")
	kind, template = split(chopprefix(catalog[i],marker),' ';limit=2)
	body = replace(template, "\\n"=>"\n")
	kind == "call" && return replace(s, "@recipe.wmma("=>body)
	kind == "definition" || error("WMMA method $key has an invalid kind")
	decl = match(r"(?m)^declare [^\n]*@recipe\.wmma\([^\n]*",s)
	decl === nothing && error("specialized WMMA declaration is absent")
	replace(s,decl.match=>body)
end
function templates(m, src)
	mark = "; RECIPE_WMMA "
	lines = readlines(IOBuffer(src))
	i = findfirst(line->startswith(line,mark),lines)
	i === nothing && error("WMMA methods are absent")
	catalog = split(chopprefix(lines[i],mark)," || ")
	raw = join(filter(line->!startswith(line,mark),lines),'\n')
	for (key, field) in (("SWIZZLE_M","swizzle-m-tiles"),("K_PARTITIONS","k-partitions"),
		("MATRIX_SPLIT_SPAN","matrix-split-span"), ("SPLIT_SPAN","split-span"), ("LOCAL_CHUNKS","local-chunks"))
		raw = replace(raw,"RECIPE_CONTRACTION_$key"=>string(m["contraction-"*field]))
	end
	result = Dict{String,String}()
	for backend in ("amd","nvidia")
		s = parallel(raw,backend=="amd")
		begin_at = findfirst("; NUMERIC BEGIN",s)
		begin_at === nothing && error("numeric operation block is absent")
		end_at = findnext("; NUMERIC END",s,first(begin_at))
		end_at === nothing && error("numeric operation block is incomplete")
		ir = s[1:first(begin_at)-1] * "@RECIPE_NUMERIC@" * s[last(end_at)+1:end]
		for (suffix,prec) in (("",FP64),("-f32",FP32),("-f16",FP16),("-f8",FP8),("-bf16",BF16),("-tf32",TF32),
				("-int8",INT8),("-int4",INT4),("-int1",INT1),("-f",FP64))
			module_ir = specialize(ir,suffix,prec)
			result[backend * ":" * (isempty(suffix) ? "default" : suffix)] = contraction(module_ir,false)
			if backend == "amd" && suffix in ("-f16","-bf16","-int8","-int4")
				matrix = contraction(module_ir,true)
				for arch in ("gfx11","gfx12")
					key = arch * suffix
					result["amd:"*key] = compose(matrix,catalog,key == "gfx12-int4" ? "gfx12-int8" : key)
				end
			end
		end
	end
	result
end

# ---- packaging (Julia 1.13.4, PackageCompiler 2.4.5, cc, tar, zstd, libzstd) ----
pkg_id(u, n) = Base.require(Base.PkgId(Base.UUID(u), n))
pkg_env(Pkg, p, o) = (Pkg.activate(p); Pkg.resolve(); Pkg.activate(joinpath(o, "env")); Pkg.add(name="PackageCompiler", version="2.4.5"))
pkg_app(pc, p, a, j) = pc.create_app(p, a; executables=["recipe" => "julia_main"], precompile_execution_file=j, filter_stdlibs=true,
	include_lazy_artifacts=false, cpu_target=pc.default_app_cpu_target(), force=true)
function package_app(o)
	o = abspath(o); r = @__DIR__; p = joinpath(o, "pkg"); a = joinpath(o, "app"); z = joinpath(o, "payload.tar.zst"); j = joinpath(o, "precompile.jl")
	mkpath(p); for f in ("Project.toml", "recipe.jl", "build.jl", "amd-nv-cpu.ll") cp(joinpath(r, f), joinpath(p, f); force=true) end
	Base.invokelatest(pkg_env, pkg_id("44cfe95a-1eb2-52ea-b672-e2afdf69b78f", "Pkg"), p, o)
	write(j, "using Recipe\n")
	Base.invokelatest(pkg_app, pkg_id("9b87118b-4619-50d2-8e1e-99f35a4d4d9d", "PackageCompiler"), p, a, j)
	run(`cc -O2 -Wall -Wextra -Wno-format-truncation -o $o/launcher $r/launcher.c -lzstd`)
	run(pipeline(`tar --format=gnu --sort=name --owner=0 --group=0 --numeric-owner --mtime=@0 -C $a -cf - .`, `zstd -q -19 -T4 -f -o $z`))
	k = readchomp(`sha256sum $z`)[1:32]; run(`$o/launcher --pack $z $k recipe $o/recipe`)
	println("built ", joinpath(o, "recipe"))
end
abspath(PROGRAM_FILE) == @__FILE__() && package_app(isempty(ARGS) ? "out" : ARGS[1])
