# Julia port of nm-z/recipe (Rust recipe.rs + cli.rs). Tracking: nm-z/recipe#2.
# Branch limits: only Project.toml amd-nv-cpu.ll recipe.jl build.jl launcher.c, ≤1,000,000 chars (wc -m), stdlib deps only.
# Layout: SHARED (types, config, encodings, parity helpers, stubs), then one `@sec NAME begin … end` submodule per
# section, each under a "# ==== NAME ====" marker. Rules for section authors:
#  · Edit only your section; touch SHARED only when unavoidable and minimally. Keep within your char budget.
#  · A section sees every SHARED name (and earlier section modules) through `using`; a private definition that reuses
#    a SHARED name fails at load, so rename it. Never define a Base-exported name in SHARED (it would shadow Base).
#  · Implement a SHARED stub as `Recipe.name(args) = …` (any section); call it as plain `name(args)`.
#  · Reach another section's private name as `Recipe.SEC.name` (resolved at run time) and list such names in your header.
#  · Rust `Result`/`?` → throw: err(msg), require(cond, msg); `panic!`/`expect`/`unwrap` failures → panic(msg).
#  · Bits that reach output must match Rust: use rs (float→int `as`), libm l* (lexp, llog = ln, …), powi, ssum (Rust
#    `.sum()` order), fmax/fmin, fmtd/fmtq/fmte/fmtp (Rust `{}` `{:?}` `{:e}` `{:.N}`). Julia's exp/log/sum/max and
#    string(::Float64) differ from Rust. Rust `sort_by` is stable like `sort!`; replicate `sort_unstable*` where ties matter.
#  · usize → Int, u64 bit math → UInt64, integer `as` narrowing → `x % T`. BTreeMap → Dict + sorted keys.
#  · No runtime state at load (devices, env, clocks): precompiled consts are baked into the sysimage. Use lazy Refs.
#  · API types (Data Model Train TrainingReport RecipeApi) keep `_`-prefixed fields: API overloads getproperty so
#    scripts chain like Rust (`recipe.data("x").target("y")`); internal code reads `x._field`.
#  · Kernel templates come from build.jl (BLD.templates) as TPL["amd:default"], TPL["nvidia:-f32"], TPL["amd:gfx11-f16"], … (backend:Rust mapping key); no CPU target.
module Recipe
using Libdl, TOML, Printf, Mmap

# ==== SHARED ====
const ROOT = @__DIR__
const LL = joinpath(ROOT, "amd-nv-cpu.ll")
include_dependency(LL); include_dependency(joinpath(ROOT, "Project.toml"))
const CFG = TOML.parsefile(joinpath(ROOT, "Project.toml"))
# Rust build env RECIPE_<X> (build.rs key table) ↔ MR["key"] ([package.metadata.recipe]) or MT["key"] ([…train]).
const MR, MT = CFG["recipe"], CFG["train"]

"`@sec NAME begin … end`: section submodule that imports every name defined so far in Recipe."
macro sec(n, b)
	u = [Expr(:., x) for x in names(__module__; all=true) if x ∉ (n, :eval, :include) && !startswith(string(x), '#')]
	esc(Expr(:toplevel, Expr(:module, true, n, Expr(:block, :(using Libdl, TOML, Printf, Mmap),
		Expr(:using, Expr(:(:), Expr(:., :., :., :Recipe), u...)), b.args...))))
end

# ---- errors ----
struct RecipeError <: Exception; msg::String end
struct Panic <: Exception; msg::String end
Base.showerror(io::IO, e::Union{RecipeError,Panic}) = print(io, e.msg)
err(m) = throw(RecipeError(string(m)))
panic(m) = throw(Panic(string(m)))
require(c::Bool, m) = c ? nothing : err(m)
checked_add(a::Integer, b::Integer, role) = ((r, o) = Base.Checked.add_with_overflow(Int(a), Int(b)); o | (r < 0) ? err("$role overflows") : r)
checked_mul(a::Integer, b::Integer, role) = ((r, o) = Base.Checked.mul_with_overflow(Int(a), Int(b)); o | (r < 0) ? err("$role overflows") : r)

# ---- Rust numeric semantics ----
"Rust `x as T` for float x: truncate, saturate, NaN → 0."
rs(::Type{T}, x::AbstractFloat) where {T<:Integer} = isnan(x) ? zero(T) : x <= typemin(T) ? typemin(T) : x >= typemax(T) ? typemax(T) : unsafe_trunc(T, x)
for f in (:exp, :log, :log2, :log10, :log1p, :expm1, :exp2, :sin, :cos, :tan, :asin, :acos, :atan, :sinh, :cosh, :tanh, :cbrt)
	g = Symbol(:l, f)
	@eval $g(x::Float64) = ccall(($(QuoteNode(f)), "libm.so.6"), Float64, (Float64,), x)
	@eval $g(x::Float32) = ccall(($(QuoteNode(Symbol(f, :f))), "libm.so.6"), Float32, (Float32,), x)
end
lpow(x::Float64, y::Float64) = ccall((:pow, "libm.so.6"), Float64, (Float64, Float64), x, y)
lpow(x::Float32, y::Float32) = ccall((:powf, "libm.so.6"), Float32, (Float32, Float32), x, y)
latan2(y::Float64, x::Float64) = ccall((:atan2, "libm.so.6"), Float64, (Float64, Float64), y, x)
lhypot(x::Float64, y::Float64) = ccall((:hypot, "libm.so.6"), Float64, (Float64, Float64), x, y)
"Rust `powi` (compiler-rt __powidf2: square-and-multiply, reciprocal last)."
function powi(a::T, b::Integer) where {T<:AbstractFloat}
	r, n = one(T), Int32(b)
	while true
		isodd(n) && (r *= a); n = div(n, Int32(2)); n == 0 && break; a *= a
	end
	b < 0 ? one(T) / r : r
end
"Rust `Iterator::sum` for floats: left fold from -0.0."
ssum(x) = foldl(+, x; init=-0.0)
ssum(f, x) = foldl((a, v) -> a + f(v), x; init=-0.0)
"Rust f64::max/min (NaN-ignoring)."
fmax(a, b) = isnan(a) ? b : isnan(b) ? a : max(a, b)
fmin(a, b) = isnan(a) ? b : isnan(b) ? a : min(a, b)
"Rust f64::round (ties away); Julia round(x) is Rust round_ties_even."
rround(x) = round(x, RoundNearestTiesAway)
logistic(v) = 1.0 / (1.0 + lexp(-v))
# shortest round-trip digits: value = 0.d × 10^p
function sdig(x::AbstractFloat)
	s = string(abs(x)); i = findfirst(c -> c == 'e' || c == 'f', s)
	m, e = i === nothing ? (s, 0) : (s[1:i-1], parse(Int, s[i+1:end]))
	a, b = split(m, '.'); d = a * b; p = length(a) + e; k = findfirst(!=('0'), d); d = rstrip(d[k:end], '0'); p -= k - 1
	# Ryu breaks an exact tie between two shortest strings to even; Rust's Dragon rounds the tie up.
	u = (big(10) // 1)^(p - length(d)); t = string(parse(BigInt, d) + 1)
	if 2 * (Rational{BigInt}(abs(x)) - parse(BigInt, d) * u) == u && parse(typeof(x), t * "e" * string(p - length(d))) == abs(x)
		p += length(t) - length(d); d = rstrip(t, '0')
	end
	(String(d), p)
end
_nf(x) = isnan(x) ? "NaN" : x > 0 ? "inf" : "-inf"
"Rust `{}` for f32/f64."
function fmtd(x::AbstractFloat)
	isfinite(x) || return _nf(x); g = signbit(x) ? "-" : ""; x == 0 && return g * "0"
	d, p = sdig(x); n = length(d)
	g * (p <= 0 ? "0." * "0"^-p * d : p >= n ? d * "0"^(p - n) : d[1:p] * "." * d[p+1:end])
end
"Rust `{:e}`."
fmte(x::AbstractFloat) = !isfinite(x) ? _nf(x) : x == 0 ? (signbit(x) ? "-0e0" : "0e0") :
	((d, p) = sdig(x); (signbit(x) ? "-" : "") * d[1:1] * (length(d) > 1 ? "." * d[2:end] : "") * "e" * string(p - 1))
"Rust `{:?}`."
fmtq(x::AbstractFloat) = !isfinite(x) ? _nf(x) : x != 0 && !(oftype(x, 1e-4) <= abs(x) < oftype(x, 1e16)) ? fmte(x) : ((s = fmtd(x)); occursin('.', s) ? s : s * ".0")
"Rust `{:.N}` (exact value, ties to even)."
fmtp(x::AbstractFloat, n::Integer) = isfinite(x) ? Printf.format(Printf.Format("%.$(n)f"), x) : _nf(x)
"Rust `{:?}` for strings: quoted with Rust escapes."
fmts(s::AbstractString) = "\"" * join(c == '"' ? "\\\"" : c == '\\' ? "\\\\" : c == '\n' ? "\\n" : c == '\t' ? "\\t" : c == '\r' ? "\\r" : c == '\0' ? "\\0" : string(c) for c in s) * "\""
"Copy an immutable struct with some fields replaced (Rust `S { f: v, ..s }`)."
with(x::T; kw...) where {T} = T((get(kw, f, getfield(x, f)) for f in fieldnames(T))...)
fieldeq(x::T, y::T) where {T} = all(getfield(x, f) == getfield(y, f) for f in fieldnames(T))

# ---- float encoding (recipe.rs 5607-5750, build.rs 8-150) ----
struct FL; sign::UInt8; exp::UInt8; man::UInt8 end
bias(l::FL) = (UInt64(1) << (l.exp - 1)) - 1
bits(l::FL) = l.sign + l.exp + l.man
power(e::Integer) = e > 1024 ? Inf : e < -1074 ? 0.0 : powi(2.0, e)
function pack(l::FL, v::Float64)
	e, m, z = Int(l.exp), Int(l.man), Int(bias(l))
	s = (reinterpret(UInt64, v) >> 63) << (e + m); el = (UInt64(1) << e) - 1; ml = UInt64(1) << m
	isnan(v) && return s | el << m | UInt64(1) << (m - 1)
	isinf(v) && return s | el << m
	v == 0 && return s
	a = abs(v); x = rs(Int64, floor(llog2(a)))
	if x < 1 - z
		q = rs(UInt64, round(a / power(1 - z) * Float64(ml)))
		return q == ml ? s | UInt64(1) << m : s | q
	end
	q = rs(UInt64, round((a / power(x) - 1.0) * Float64(ml)))
	q == ml && (q = UInt64(0); x += 1)
	x + z >= Int(el) ? s | el << m : s | UInt64(x + z) << m | q
end
function unpack(l::FL, b::UInt64)
	e, m, z = Int(l.exp), Int(l.man), Int(bias(l)); el = (UInt64(1) << e) - 1; ml = UInt64(1) << m
	x = b >> m & el; q = b & (ml - 1)
	r = x == el ? (q == 0 ? Inf : NaN) : x == 0 ? (q == 0 ? 0.0 : power(1 - z) * Float64(q) / Float64(ml)) :
		power(Int(x) - z) * (1.0 + Float64(q) / Float64(ml))
	b >> (e + m) != 0 ? -r : r
end
struct FF; arithmetic::FL; storage::FL end
native(s, e, m) = (l = FL(s, e, m); FF(l, l))
computed(e, m) = FF(FL(1, e, m), FL(1, 11, 52))
const F8, F16, F32, F64, B16 = native(1, 5, 2), native(1, 5, 10), native(1, 8, 23), native(1, 11, 52), native(1, 8, 7)
const T32 = FF(FL(1, 8, 10), FL(1, 8, 23))
bytes(f::FF) = cld(Int(bits(f.storage)), 8)
pack(f::FF, v::Float64) = pack(f.storage, unpack(f.arithmetic, pack(f.arithmetic, v)))
unpack(f::FF, b::UInt64) = unpack(f.arithmetic, pack(f.arithmetic, unpack(f.storage, b)))
struct IF; bits::UInt8 end
bytes(f::IF) = cld(Int(f.bits), 8)
pack(f::IF, v::Float64) = (n = Int(f.bits); reinterpret(UInt64, clamp(rs(Int64, round(v)), -(1 << (n - 1)), (1 << (n - 1)) - 1)) & ((UInt64(1) << n) - 1))
unpack(f::IF, b::UInt64) = (n = 64 - Int(f.bits); Float64(reinterpret(Int64, b << n) >> n))
"Rust enum Compute: kind ∈ :f :fp :int :bf :tf; `f` for floats, `i` for :int (unused field canonical)."
struct Compute; kind::Symbol; f::FF; i::IF end
Compute(k::Symbol, f::FF) = Compute(k, f, IF(0))
Compute(i::IF) = Compute(:int, F64, i)
const FP8, FP16, FP32, FP64 = Compute(:fp, F8), Compute(:fp, F16), Compute(:fp, F32), Compute(:fp, F64)
const INT1, INT4, INT8 = Compute(IF(1)), Compute(IF(4)), Compute(IF(8))
const BF16, TF32 = Compute(:bf, B16), Compute(:tf, T32)
bytes(c::Compute) = c.kind == :int ? bytes(c.i) : c.kind == :f ? bytes(F64) : bytes(c.f)
pack(c::Compute, v::Float64) = c.kind == :int ? pack(c.i, v) : pack(c.f, v)
unpack(c::Compute, b::UInt64) = c.kind == :int ? unpack(c.i, b) : unpack(c.f, b)
optimizer_epsilon(c::Compute, v) = (r = unpack(c, pack(c, v)); c.kind != :int && r == 0 ? unpack(c.f.arithmetic, UInt64(1) << c.f.arithmetic.man) : r)
below_one(c::Compute, v) = (r = unpack(c, pack(c, v)); c.kind != :int && r >= 1 ? unpack(c.f.arithmetic, pack(c.f.arithmetic, 1.0) - 1) : r)
saved_fields(c::Compute) = c.kind == :int ? ("int", (c.i.bits, 0x00, 0x00, 0x00)) :
	(string(c.kind), (bits(c.f.storage), c.f.arithmetic.exp, c.f.arithmetic.man, c.f.storage.man))
_pick(cs, v) = (i = findfirst(c -> saved_fields(c)[2] == v, cs); i === nothing ? nothing : cs[i])
"Compute::saved(family, [bits, exp, man, storage_man]) → Compute or nothing."
function saved(fam::AbstractString, v::NTuple{4,UInt8})
	b, e, m, sm = v
	fam == "f" ? (b == bits(F64.storage) && sm == F64.storage.man && e != 0 && m != 0 && Int(e) + Int(m) < 64 ? Compute(:f, computed(e, m)) : nothing) :
	fam == "fp" ? _pick((FP8, FP16, FP32, FP64), v) : fam == "int" ? _pick((INT1, INT4, INT8), v) :
	fam == "bf" ? _pick((BF16,), v) : fam == "tf" ? _pick((TF32,), v) : nothing
end
label(c::Compute) = c.kind == :f ? "f($(c.f.arithmetic.exp),$(c.f.arithmetic.man))" : c.kind == :int ? "int$(c.i.bits)" : "$(c.kind)$(bits(c.f.storage))"

# ---- config (recipe.rs 10398-10587) ----
number(n, v) = (x = Float64(v); isfinite(x) && x > 0 ? x : err("$n must be finite and positive"))
fraction(n, v) = (x = number(n, v); require(x <= 1, "$n must not exceed one"); x)
cnt(n, v) = v isa Integer && v >= 0 ? Int(v) : err("invalid $n: invalid digit found in string")
natural(n, v) = (x = cnt(n, v); require(x != 0, "$n must be positive"); x)
arguments(a, b) = [Float64(a), Float64(b), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
struct Config
	kmeans_iterations::Int; svm_iterations::Int; svm_rate::Float64; svm_regularization::Float64; svm_epsilon::Float64
	tree_depth::Int; tree_min_rows::Int; forest_feature_fraction::Float64; bayes_prior_precision::Float64
	bayes_noise_variance::Float64; bayes_variance_epsilon::Float64; boost_iterations::Int; boost_rate::Float64
	catboost_prior::Float64; catboost_borders::Int; xgboost_regularization::Float64; xgboost_min_gain::Float64
	lightgbm_bins::Int; lightgbm_leaves::Int; quantization_block::Int; surrogate_epochs::Int; surrogate_width::Int
	surrogate_rate::Float64; initial::Float64; beta1::Float64; beta2::Float64; epsilon::Float64; decay::Float64
	progress_refresh_hz::Int; random_seed::Int; activation::NTuple{8,Float64}; precision::Compute
end
"Config::load. Field order above is Rust's; `with(c; precision=p)` replaces fields."
function load_config()
	N(n, k) = natural(n, MT[k]); R(n, k) = number(n, MT[k])
	Config(N("kmeans iterations", "kmeans-iterations"), N("SVM iterations", "svm-iterations"), R("SVM learning rate", "svm-learning-rate"),
		R("SVM regularization", "svm-regularization"), R("SVM epsilon", "svm-epsilon"), N("tree depth", "tree-depth"),
		N("tree minimum rows", "tree-min-rows"), fraction("forest feature fraction", MT["forest-feature-fraction"]),
		R("Bayes prior precision", "bayes-prior-precision"), R("Bayes noise variance", "bayes-noise-variance"),
		R("Bayes variance epsilon", "bayes-variance-epsilon"), N("boost iterations", "boost-iterations"),
		fraction("boost learning rate", MT["boost-learning-rate"]), R("CatBoost ordered prior", "catboost-ordered-prior"),
		N("CatBoost border count", "catboost-border-count"), R("XGBoost L2 regularization", "xgboost-l2-regularization"),
		R("XGBoost minimum gain", "xgboost-minimum-gain"), N("LightGBM histogram bins", "lightgbm-histogram-bins"),
		N("LightGBM leaves", "lightgbm-leaves"), N("quantization block weights", "quantization-block-weights"),
		N("surrogate epochs", "surrogate-epochs"), N("surrogate width", "surrogate-width"), R("surrogate rate", "surrogate-rate"),
		R("initial weight", "initial-weight"), R("AdamW beta1", "adamw-beta1"), R("AdamW beta2", "adamw-beta2"),
		R("AdamW epsilon", "adamw-epsilon"), R("AdamW weight decay", "adamw-weight-decay"), N("progress refresh Hz", "progress-refresh-hz"),
		N("random seed", "random-seed"), (R("leak slope", "leak-slope"), R("PReLU slope", "prelu-slope"), R("ELU alpha", "elu-alpha"),
		R("SELU alpha", "selu-alpha"), R("SELU scale", "selu-scale"), R("GELU scale", "gelu-scale"), R("GELU cubic", "gelu-cubic"),
		R("Huber threshold", "huber-threshold")), FP64)
end

# ---- globals (recipe.rs 6894-6962) ----
const RUN = Threads.Atomic{UInt64}(0)
const INTERRUPTED, INTERRUPT_CHECKPOINTED = Threads.Atomic{Bool}(false), Threads.Atomic{Bool}(false)
const SIGINT, INTERRUPTED_EXIT = 2, 130
const DEBUG_LOG_PATH = joinpath(ROOT, "recipe.log")
const DEBUG_LOG = Ref{Any}(nothing); const DEBUG_LOCK = ReentrantLock()
function debug(m)
	haskey(ENV, "RECIPE_DEBUG") || return
	lock(DEBUG_LOCK) do
		DEBUG_LOG[] === nothing && (DEBUG_LOG[] = try open(DEBUG_LOG_PATH, "w") catch e; err("cannot open $DEBUG_LOG_PATH: $(sprint(showerror, e))") end)
		println(DEBUG_LOG[], m); flush(DEBUG_LOG[])
	end
end
@enum Backend::UInt8 Amd=1 Nvidia=2
const VP = Ptr{Cvoid}

# ---- model DSL types (recipe.rs 6965-7103) ----
@enum Activation::UInt8 ALinear ACos AExp ALog ALn AHuber ATan ARelu ALeak ASigmoid ATanh ASelu AGelu ASilu AElu APrelu
@enum BlockNormalization::UInt8 NBatch NLayer
"Rust Residual: kind :layer(a) :conv(a=filters, b=kernel) :activation(act)."
struct Residual; kind::Symbol; a::Int; b::Int; act::Activation end
struct Estimator; fit::Function; validate::Function; param::Int; name::String end
Base.:(==)(x::Estimator, y::Estimator) = x.param == y.param && x.name == y.name
"Rust Operation: kind :layer(a) :conv(a,b) :pool(a) :estimator(est) :attention(a) :rnn(a) :gru(a) :lstm(a) :residual(parts) :moe(a=top_k, parts) :perceptron(a)."
struct Operation; kind::Symbol; a::Int; b::Int; est::Union{Nothing,Estimator}; parts::Vector{Residual} end
Operation(k::Symbol, a=0, b=0) = Operation(k, a, b, nothing, Residual[])
struct Block; operation::Operation; activation::Activation; normalization::Union{Nothing,BlockNormalization}; quantization::UInt16; profile::Bool end
Base.:(==)(x::T, y::T) where {T<:Union{Operation,Block}} = fieldeq(x, y)
struct LossFunction; c::UInt8 end   # 0 mse 1 rmse 2 huber 3 mae 4 bce/ce 6 focal
struct Metric; c::UInt8 end         # 0 Run 1 Loss 2 R2 3 Time 4 Epoch 5 blck 6 atvn 7 norm 8 tok 9 quant 10 tile
struct Model; _blocks::Vector{Block}; _loss::LossFunction; _quantization::UInt16 end
struct Auto end; struct ZScore end; struct Batch end; struct Adamw end; struct RecipeApi end
const CHAR_IDS = collect("\t\n !\"#\$%&'()*+,-./0123456789:;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_`abcdefghijklmnopqrstuvwxyz{|}~¦±€")

# ---- graph types (recipe.rs 9278-9408) ----
struct Shape; channels::Int; length::Int end
elements(s::Shape) = s.channels * s.length
@enum Primitive::Int32 PContraction=0 PPool=2 PAttention=4 PScan=5 PElementwise=6 PNormalize=8 PPredictor=9
@enum ScalarOpcode::Int32 SAdd=0 SConstant=1 SParameter=2 SSubtract=3 SMultiply=4 SDivide=5 SAbsolute=6 SExp=7 SLog=8 SSin=10 SCos=11 STanh=12 SGreater=13 SStraightThrough=14 SSelect=15
@enum PredictorOpcode::Int32 POFeature PORow POConstant POLoad POStore PODuplicate POAdd POSubtract POMultiply PODivide POGreater POChoose PONearest POAffine
struct ScalarProgram; v::Vector{Float64} end
ScalarProgram() = ScalarProgram(Float64[])
op(p::ScalarProgram, o::ScalarOpcode, l, r) = (n = Float64(length(p.v) ÷ 3); push!(p.v, Float64(Int32(o)), l, r); n)
constant(p::ScalarProgram, x) = op(p, SConstant, x, 0.0)
"Both branches are straight-line SSA: drop the untaken one by selection, never by multiply masking (0*inf = NaN)."
select(p::ScalarProgram, c, x) = op(p, SSelect, c, x)
choose(p::ScalarProgram, c, y, n) = (o = constant(p, 1.0); i = op(p, SSubtract, o, c); a = select(p, c, y); b = select(p, i, n); op(p, SAdd, a, b))
unary(p::ScalarProgram, o::ScalarOpcode, x) = op(p, o, x, 0.0)
mutable struct Node
	op::Primitive; source::Int32; second::Int32; input::Shape; output::Shape; offset::Int; parameters::Int
	argument::Vector{Float64}; program_offset::Int; program_count::Int; block_index::Int; block_kind::String
end
node_identity(n::Node, i) = "block $(n.block_index) $(n.block_kind), node $i $(string(n.op)[2:end]), input $(n.input.channels)x$(n.input.length), output $(n.output.channels)x$(n.output.length), offset=$(n.offset) count=$(n.parameters), source=$(n.source)"
mutable struct TrainingState; moments::Vector{Float64}; variances::Vector{Float64}; best_loss::Vector{Float64}; trained_samples::Vector{UInt64}; epoch::Int; training_rows::Int end
TrainingState() = TrainingState(Float64[], Float64[], Float64[], UInt64[], 0, 0)
struct StorageFormat; code::UInt16 end
mutable struct StoredWeight; format::StorageFormat; count::Int; bytes::Vector{UInt8}; codebook::Vector{Float64}; arithmetic::Vector{Float64} end
"Rust Graph (Clone → deepcopy)."
mutable struct Graph
	nodes::Vector{Node}; parameters::Vector{Float64}; frozen::Vector{UInt8}; programs::Vector{Float64}
	stored::Vector{Union{Nothing,StoredWeight}}; input::Shape; output::Shape; source::Int32; state::TrainingState
	block_index::Int; block_kind::String
end
Graph(s::Shape) = Graph(Node[], Float64[], UInt8[], Float64[], Union{Nothing,StoredWeight}[], s, s, Int32(-1), TrainingState(), 0, "")
refresh_storage(g::Graph, c::Config) = encode_graph_storage(g, c)
struct PredictorProgram; code::Vector{Float64}; locals::Int; stack::Int; table::Vector{Float64} end

# ---- data types (recipe.rs 15475-15531) ----
const DataSchema = Vector{Tuple{String,String}}
mutable struct Prepared
	samples::Vector{Float64}; targets::Vector{Float64}; target_width::Int; rows::Int; source_rows::Int; features::Int
	schema::DataSchema; sequence::Union{Nothing,Shape}; target_categorical::Bool; norm_mean::Vector{Float64}
	norm_scale::Vector{Float64}; identities::Vector{UInt64}; fitted::Vector{PredictorProgram}
end
mutable struct Data
	_sources::Vector{String}; _tests::Vector{String}; _autoregressive::Bool; _target::Vector{String}; _exclusions::Vector{String}
	_broadcast::Bool; _normalize::Bool; _split::Float64; _prepared::Union{Nothing,Prepared,RecipeError}  # OnceLock<Result<Prepared>>
end
mutable struct Table; name::String; headers::Vector{String}; rows::Vector{Vector{String}} end
"Rust FeatureType: kind :numeric, :categorical(cats), :text(n)."
struct FeatureType; kind::Symbol; cats::Vector{String}; n::Int end

# ---- schedule / native IR types (recipe.rs 1951-2283, 4790-4800, 5136-5151, 10419-10456) ----
struct Tile; m::UInt32; n::UInt32; k::UInt32 end
struct NativeContractionTiles; forward::Tile; gradient::Tile; previous::Tile; gradient_shape::Tile; parameters::Int end
struct NativeContractionShapes; forward::Tile; gradient::Tile; previous::Tile; parameters::Int end
mutable struct NativeSchedule
	matrix::Bool; block::UInt32; tile::Tile; register_m::UInt32; register_n::UInt32; register_count::UInt32; fragment_k::UInt32
	chunk_k::UInt32; chunk_values::UInt32; chunk_bias_values::UInt32; scratch_base::Int32; shared_values::UInt32
	contractions::Vector{Union{Nothing,NativeContractionTiles}}; attention::Vector{Union{Nothing,Tile}}
end
struct NativeLayout; values::Vector{Int}; contexts::Vector{Int}; adjoints::Vector{Int}; values_bytes::Int; contexts_bytes::Int; adjoints_bytes::Int end
"Rust BackendTarget without Cpu: backend Amd (gfx…) or Nvidia (sm_…)."
struct BackendTarget; backend::Backend; architecture::String end
struct NativePrecision; model::Compute; state::Compute; source::String; model_type::String; state_type::String; epoch_layout::String end
mutable struct NativeArtifact; backend::BackendTarget; layout::NativeLayout; precision::NativePrecision; artifact::Vector{UInt8}; path::String; storage::Vector{UInt8} end
const NATIVE_FORWARD_SYMBOL, NATIVE_EPOCH_SYMBOL, NATIVE_MODEL_LOAD_SYMBOL = "recipe_model_forward", "recipe_model_epoch", "recipe_model_load"
const NATIVE_FORWARD_LAYOUT, NATIVE_MODEL_LOAD_LAYOUT = "888844", "884"
const NATIVE_EPOCH_LAYOUT_FP64, NATIVE_EPOCH_LAYOUT_FP32 = "8888888888884488888884", "8888888888884444444444"
const NATIVE_SCALAR_PARTITIONS, NATIVE_SCRATCH_ROW_VALUES = 4096, 4
const NATIVE_SPLIT_SPAN = natural("contraction split span", MR["contraction-split-span"])
const NATIVE_MATRIX_SPLIT_SPAN = natural("contraction matrix split span", MR["contraction-matrix-split-span"])
const NATIVE_K_PARTITIONS = natural("contraction K partitions", MR["contraction-k-partitions"])
"NativePrecision::new: (template suffix, model type, state, state type, epoch layout) per Compute."
function native_precision(c::Compute)
	L, S = NATIVE_EPOCH_LAYOUT_FP32, FP32
	t = c.kind == :f ? ("-f", "double", FP64, "double", NATIVE_EPOCH_LAYOUT_FP64) :
		c == FP64 ? ("default", "double", FP64, "double", NATIVE_EPOCH_LAYOUT_FP64) : c == FP32 ? ("-f32", "float", S, "float", L) :
		c == FP16 ? ("-f16", "half", S, "float", L) : c == FP8 ? ("-f8", "i8", S, "float", L) : c == BF16 ? ("-bf16", "i16", S, "float", L) :
		c == TF32 ? ("-tf32", "float", S, "float", L) : c == INT8 ? ("-int8", "i8", S, "float", L) :
		c == INT4 ? ("-int4", "i8", S, "float", L) : c == INT1 ? ("-int1", "i8", S, "float", L) :
		err("$(label(c)) has no native precision composition")
	NativePrecision(c, t[3], t[1], t[2], t[4], t[5])
end
@enum NativeMatrix::UInt8 Gfx11 Gfx12
mutable struct NodePlan; node::Node; value::Int; context::Int; adjoint::Int; stored::Union{Nothing,StoredWeight}; storage_offset::Int end
mutable struct NativeModelIr; graph::Graph; layout::NativeLayout; precision::NativePrecision; rows::Int; schedule::NativeSchedule; plans::Vector{NodePlan}; storage_bytes::Int end
struct ModelPointers; source::String; second::String; value::String; context::String; delta::String; weights::String; source_adjoint::String; second_adjoint::String end
Base.@kwdef struct PartitionedLoop; count::Int; partitions::Int; columns::Int; value_type::String; pointer_type::String; scratch::String; zero::String; gradients::Vector{Tuple{Int,String}} end
# program_ir contexts (recipe.rs 141-172, 959-977, 1407-1550); `literal(value::Float64, ty::String)::String`.
@enum NormalizeMode::UInt8 MBatch MLayer MRms MEvaluation
Base.@kwdef struct ScalarContext; value_type::String; pointer_type::String; alignment::Int; first::String; second::String; weights::String; prefix::String; literal::Function end
struct ScalarForward; code::String; value::String end
struct ScalarReverse; code::String; first_adjoint::String; second_adjoint::String; parameter_adjoint::Vector{Pair{Int,String}} end  # sorted by key
Base.@kwdef struct PredictorContext; value_type::String; pointer_type::String; alignment::Int; input::String; row::String; features::Int; weights::String; offset::Int; parameters::Int; prefix::String; literal::Function end
struct PredictorForward; code::String; value::String end
Base.@kwdef struct NormalizeContext; value_type::String; pointer_type::String; alignment::Int; source_value::String; context::String; rows::String; channels::Int; length::Int; mode::NormalizeMode; prefix::String end
struct NormalizeFragment; code::String; value::String end
Base.@kwdef struct NormalizeReverseContext; value_type::String; pointer_type::String; alignment::Int; state_type::String; state_zero::String; context::String; rows::String; channels::Int; length::Int; mode::NormalizeMode; prefix::String end
struct NormalizeReverseFragment; code::String; contribution::String end

# ---- bundle / train / report types (recipe.rs 6019-6051, 18707-18717, 19511-19560) ----
mutable struct StoredGraph; graph::Graph; model::Model; precision::Compute; inputs::Vector{String}; outputs::Vector{String}; norm_mean::Vector{Float64}; norm_scale::Vector{Float64}; target_min::Float64; target_span::Float64; bn_stats::Vector{Float64}; artifact::String end
mutable struct SemanticGraph; model::Model; precision::Compute; input::Shape; output::Shape; inputs::Vector{String}; outputs::Vector{String}; tensors::Vector{StoredWeight}; predictors::Vector{PredictorProgram}; frozen::Vector{UInt8}; state::TrainingState; norm_mean::Vector{Float64}; norm_scale::Vector{Float64}; target_min::Float64; target_span::Float64; bn_stats::Vector{Float64}; artifact::String end
mutable struct Train; _epochs::Int; _learning_rate::Float64; _log_metrics::Vector{Metric}; _stop::Union{Nothing,Float64}; _resume::Union{Nothing,String}; _save::Union{Nothing,String}; _seed::Union{Nothing,Int}; _precision::Compute end
struct Metrics; run::UInt64; epoch::Int; loss::Union{Nothing,Float64}; r2::Union{Nothing,Float64}; seconds::Float64; checkpoint::Bool; evaluation::Bool end
struct TrainingReport; _initial_loss::Float64; _final_loss::Float64; _initial_predictions::Vector{Float64}; _predictions::Vector{Float64}; _r2::Float64; _tile::Tile; _schedule::String; _run::UInt64; _epoch::Int; _seconds::Float64; _epoch_seconds::Float64 end
struct TargetScale; minimum::Float64; span::Float64 end

# ---- kernel templates (build.rs): TPL["amd:default"], TPL["nvidia:-f16"], TPL["amd:gfx12-int8"], … ----
@sec BLD begin
	include("build.jl")
end
const TPL = BLD.templates(MR, read(LL, String))

# ---- cross-section stubs: provider section, then Rust origin. Implement as `Recipe.name(…) = …`. ----
# PIR (mod program_ir): code::Vector{Float64}; contexts above; throw RecipeError for Rust EmitError (same Display text).
function emit_scalar_forward end          # (code, ::ScalarContext) → ScalarForward
function emit_scalar_reverse end          # (code, ::ScalarContext, incoming::String, …Rust args) → ScalarReverse
function emit_predictor_forward end       # (code, locals, ::PredictorContext) → PredictorForward
function emit_normalize end               # (::NormalizeContext, element) → NormalizeFragment
function emit_normalize_reverse_stats end # (::NormalizeReverseContext, delta, output_value, …) → String
function emit_normalize_reverse end       # (::NormalizeReverseContext, element, delta, …) → NormalizeReverseFragment
# IRA (NativeLayout, BackendTarget, NativeModelIr part 1, templates, emit_fixed_primitives)
function native_layout end                # NativeLayout::for_graph(graph, rows, precision)
function layout_storage end               # NativeLayout::storage(layout) → Vector{UInt8}
function native_model_ir end              # NativeModelIr::from_graph(graph, rows, precision, …) → NativeModelIr
function target_backend end               # BackendTarget::backend
function artifact_extension end           # BackendTarget::artifact_extension → "hsaco" | "ptx"
function validate_target end              # BackendTarget::validate
function backend_template end             # (backend, ::NativePrecision, matrix::Union{Nothing,NativeMatrix}, …) → String (from TPL)
function pointer_type end                 # (backend) → "ptr addrspace(1)"…
function barrier end                      # (backend) → String
function ptr_gep end                      # (backend, base, offset, name) → String
function definition_span end              # (ir, name) → Union{Nothing,Tuple{Int,Int}}
function strip_definition end             # (ir, name) → String
function prune_internal_definitions end   # (ir) → String
function emit_fixed_primitives end        # (::NativeModelIr, backend, matrix::Bool, …) → String
function align end                        # (value, boundary) → Int
# QIR (mod quantized): QuantOps generic over host decode (QIR.HostQuantOps) and IR emission (QIR.NativeQuantOps).
function dequant_iq end; function dequant_iq1 end; function dequant_q45k end; function dequant_q6k end; function dequant_scalar end
function dequant_q2k end; function dequant_q3k end; function dequant_q8k end; function dequant_iq4 end; function dequant_nf4 end
# IRB (NativeModelIr part 2, loss IR, loops)
function emit_model end                   # NativeModelIr::emit(ir, backend, …) → String (full module IR)
function emit_pointers end                # NativeModelIr::emit_pointers(ir, backend, index, …) → ModelPointers
function emit_partitioned_loop end        # (ir::IOBuffer|String, index, name, ::PartitionedLoop, …)
function emit_fixed_loop end              # (ir, index, name, …)
function accumulate_owned end             # (target, value, ty, pointer, prefix) → String
function type_literal end                 # (ty, value) → String
function native_literal end               # (precision::Compute, ty, value) → String
function normalize_mode end               # (value::Float64) → NormalizeMode
function integer_argument end             # (value::Float64, role) → Int32
function alignment end                    # (ty) → Int
function loss_threshold end               # (precision, ty) → String
function emit_loss_value end; function emit_loss_gradient end
# TOOL (toolchain, compile pipeline, tiles, geometry)
function compile_model end                # (::BackendTarget, graph, precision, rows, schedule, …) → NativeArtifact
function compile_native_artifact end      # (target, source, output, …) → Vector{UInt8}
function native_artifact_key end          # (target, ir) → String
function native_artifact_directory end    # (key) → String
function kernel_resources end             # (diagnostic) → Vector of (name, registers, scalars, occupancy)
function native_amd_compiler end; function native_nvidia_compiler end; function native_amd_library end
function native_contraction_shapes end    # (graph, rows) → Vector{Union{Nothing,NativeContractionShapes}}
function native_attention_shared_values end; function native_attention_tile end; function native_attention_tiles end
function native_tiles end; function native_contraction_partial_per_chunk end; function native_contraction_tile end
function native_contraction_shared_values end; function native_gradient_values end
function geometry end; function amd_resources end; function nvidia_resources end   # Rust geometry, amd, nvidia
# BUNDLE (mod bundle: .ogdl save/load)
function bundle_artifact_key end          # bundle::artifact_key(model, schema, precision, graph, target) → String
function load_semantic end                # (path) → (DataSchema, Vector{SemanticGraph})
function save_semantic end; function save_semantic_graphs end; function restore end
function run_infer end                    # (path, input, forward::Function(::SemanticGraph, samples)) → Vector{Float64}
# QUANT (host codecs, IQ grids, StorageFormat)
function quantization end                 # (code::UInt16) → name String
function fp16 end; function unfp16 end; function put_half end; function half end
function valid end; function spec end; function encode end; function unavailable end; function selection end
function tensor end; function decompress end; function nf4_codebook end
# API (Model DSL, Recipe, losses, metrics, Train, reports, CLI)
function julia_main end                   # ()::Cint — cli.rs main: recipe [--device <name>] <source.jl> [export]
function loss_name end; function loss_value end   # LossFunction::name / ::value(l, prediction, target, threshold)
function description end                  # Model::description(model, metrics)
function model_loss end; function coefficient end; function predicted_char end
# GRAPH (lowering)
function encode_graph_storage end         # (graph, config)
function compile end                      # (model, prepared, targets, …) → Graph (recipe.rs 9436)
function materialize_saved_graph end; function append_graph end; function lower_block end
function stored_graph end; function output_bias_offset end; function initialize_graph end
# GPU (NativeTape, Buffer, Cuda, Hsa, NativeProgram, devices)
function native_tape end                  # NativeTape::new(graph, samples, targets, device, precision, loss)
function forward end; function epoch end; function predictions end; function inject_bn_stats end; function extract_bn_stats end
function observe end; function advance end; function weights end; function optimizer_state end; function capture end
function tape_tile end; function tape_schedule end   # NativeTape::tile / ::schedule
function checkpoint end; function graph_rows_buffer end; function node_context end; function structural end; function narrow end
function devices end; function device end; function selected_gpu end; function print_devices end; function native_target_label end
# ML (classical estimators, predictor programs, surrogate)
function fit_svm end; function fit_forest end; function fit_bayes end; function fit_xgboost end; function fit_lightgbm end
function fit_catboost end; function fit_kmeans end; function fit_knn end
function valid_estimator end; function positive_estimator end; function cluster_estimator end; function neighbor_estimator end
function evaluate end                     # PredictorProgram::evaluate(p, row, query) → Float64
function fit_surrogate end; function surrogate_model end; function graph_inputs end; function predict_rows end
function parallel_map end; function next_random end; function distance end; function nearest end
# DATAA (Data API, sample builder, images, prepare)
function prepare end                      # (data) → Prepared (cached in data._prepared)
function prepare_data end; function resolve_path end; function data_sources end   # IntoDataSources
# DATAB (decoders, features, shuffle)
function decode_tables end; function parse_table end; function infer_feature end; function categories end
function encode_feature end; function shuffle_rows end; function zip_entries end; function zlib_inflate end; function inflate end

# ==== PIR ====
@sec PIR begin
# recipe.rs 4-1950 (mod program_ir): scalar/predictor/normalize LLVM IR emission. Budget 58,000. Parity: IR text.
# Opcodes stay Int32 values (ScalarOpcode/PredictorOpcode numbering); EmitError → err with Rust's Display text.
bad(k, v) = err("$k program has invalid operand $(fmtd(Float64(v)))")
int(v, k) = isfinite(v) && isinteger(v) && -2.0^31 <= v <= 2.0^31 - 1 ? Int(v) : bad(k, v)
B(o, t, n, f, a, b) = (println(o, "$n = call $t @recipe.$f($t $a, $t $b)"); n)
G(o, t, n, a, b) = (println(o, "$n.condition = call i1 @recipe.ogt($t $a, $t $b)\n$n = call $t @recipe.from.u1(i1 $n.condition)"); n)
const SB, SU = Dict(0 => "add", 3 => "sub", 4 => "mul", 5 => "div"), Dict(6 => "abs", 7 => "exp", 8 => "log", 10 => "sin", 11 => "cos", 12 => "tanh")
function sparse(c)
	length(c) % 3 == 0 || err("scalar program has invalid width $(length(c))")
	[(o = int(c[i], "scalar opcode"); o in 0:15 && o != 9 || err("scalar program has invalid opcode $o"); (o, c[i+1], c[i+2])) for i in 1:3:length(c)]
end
sref(v, vs, x) = (i = int(v, "scalar reference"); i == -2 ? x.second : i == -1 ? x.first : 0 <= i < length(vs) ? vs[i+1] : err("scalar program references unavailable value $i"))
spar(l) = (p = int(l, "scalar parameter"); p < 0 ? bad("scalar parameter", l) : p)
function Recipe.emit_scalar_forward(c, x::ScalarContext)
	I = sparse(c); o = IOBuffer(); vs = String[]; t, pt, L = x.value_type, x.pointer_type, x.literal
	for (k, (op, l, r)) in enumerate(I)
		n = "%$(x.prefix).scalar.$(k-1)"; S = v -> sref(v, vs, x)
		push!(vs, op == 1 ? L(l, t) :
			op == 2 ? (p = spar(l); println(o, "$n.ptr = getelementptr inbounds $t, $pt $(x.weights), i32 $p\n$n = load $t, $pt $n.ptr, align $(x.alignment)"); n) :
			op == 14 ? S(l) :
			op == 15 ? (a = S(l); b = S(r); z = L(0.0, t); println(o, "$n.condition = call i1 @recipe.ogt($t $a, $t $z)\n$n = select i1 $n.condition, $t $b, $t $z"); n) :
			op == 13 ? G(o, t, n, S(l), S(r)) : haskey(SB, op) ? B(o, t, n, SB[op], S(l), S(r)) :
			(a = S(l); println(o, "$n = call $t @recipe.$(SU[op])($t $a)"); n))
	end
	isempty(vs) && err("scalar program has invalid width 0")
	ScalarForward(String(take!(o)), vs[end])
end
function Recipe.emit_scalar_reverse(c, x::ScalarContext, inc)
	I = sparse(c); o = IOBuffer(); t, L, P = x.value_type, x.literal, x.prefix; vs = String[]; pf = Int[]; n = length(I)
	for (k, (op, l, r)) in enumerate(I)
		push!(pf, op == 2 ? spar(l) : -1)
		push!(vs, op == 1 ? L(l, t) : op == 14 ? sref(l, vs, x) : "%$P.scalar.$(k-1)")
	end
	z = L(0.0, t); A = fill(z, n); f = s = z; q = 0; n > 0 && (A[n] = inc)
	nm(a) = (r = "%$P.$a.$q"; q += 1; r)
	ad(v, c) = (i = int(v, "scalar reference"); i == -2 ? (s = B(o, t, nm("adjoint"), "add", s, c)) : i == -1 ? (f = B(o, t, nm("adjoint"), "add", f, c)) :
		0 <= i < n ? (A[i+1] = B(o, t, nm("adjoint"), "add", A[i+1], c)) : err("scalar program references unavailable value $i"))
	ng(v) = (m = nm("neg"); println(o, "$m = call $t @recipe.neg($t $v)"); m)
	b(a, f, u, v) = B(o, t, nm(a), f, u, v)
	w(m, s) = println(o, "$m = $s")
	for k in n:-1:1
		op, l, r = I[k]; a = A[k]
		lf = op in (1, 2) ? "" : sref(l, vs, x)
		rt = op in (0, 3, 4, 5, 13, 14, 15) ? sref(r, vs, x) : ""
		if op == 0; ad(l, a); ad(r, a)
		elseif op == 14; ad(r, a)
		elseif op == 3; ad(l, a); ad(r, ng(a))
		elseif op == 4; u = b("mul.left", "mul", a, rt); v = b("mul.right", "mul", a, lf); ad(l, u); ad(r, v)
		elseif op == 5; u = b("div.left", "div", a, rt); sq = b("div.square", "mul", rt, rt); nu = b("div.numerator", "mul", a, lf); v = ng(b("div.raw", "div", nu, sq)); ad(l, u); ad(r, v)
		elseif op == 6
			ne = nm("abs.negative"); po = nm("abs.positive"); w(ne, "call i1 @recipe.olt($t $lf, $t $z)"); w(po, "call i1 @recipe.ogt($t $lf, $t $z)")
			g = ng(a); u = nm("abs.upper"); w(u, "select i1 $po, $t $a, $t $z"); v = nm("abs.contribution"); w(v, "select i1 $ne, $t $g, $t $u"); ad(l, v)
		elseif op == 7; ad(l, b("exp", "mul", a, vs[k]))
		elseif op == 8; ad(l, b("log", "div", a, lf))
		elseif op == 10; u = nm("sin.cosine"); w(u, "call $t @recipe.cos($t $lf)"); ad(l, b("sin", "mul", a, u))
		elseif op == 11; u = nm("cos.sine"); w(u, "call $t @recipe.sin($t $lf)"); ad(l, ng(b("cos.raw", "mul", a, u)))
		elseif op == 12; sq = b("tanh.square", "mul", vs[k], vs[k]); ad(l, b("tanh", "mul", a, b("tanh.base", "sub", L(1.0, t), sq)))
		elseif op == 15; u = nm("select.condition"); w(u, "call i1 @recipe.ogt($t $lf, $t $z)"); v = nm("select.contribution"); w(v, "select i1 $u, $t $a, $t $z"); ad(r, v)
		end
	end
	pm = Dict{Int,String}()
	for k in 1:n
		p = pf[k]; p < 0 || (pm[p] = haskey(pm, p) ? B(o, t, nm("adjoint"), "add", pm[p], A[k]) : A[k])
	end
	ScalarReverse(String(take!(o)), f, s, sort!(collect(pm); by=first))
end
function Recipe.emit_predictor_forward(c, nl, x::PredictorContext)
	length(c) % 2 == 0 || err("predictor program has invalid width $(length(c))")
	I = [(y = int(c[i], "predictor opcode"); 0 <= y <= 13 || err("predictor program has invalid opcode $y"); (y, c[i+1])) for i in 1:2:length(c)]
	o = IOBuffer(); t, pt, al, L, P, F, W, R, In, Of = x.value_type, x.pointer_type, x.alignment, x.literal, x.prefix, x.features, x.weights, x.row, x.input, x.offset
	st = String[]; lv = fill(L(0.0, t), nl); q = 0; z = L(0.0, t)
	nm(a) = (r = "%$P.predictor.$a$q"; q += 1; r)
	pop() = isempty(st) ? err("predictor program stack underflows") : pop!(st)
	loc(a) = (i = int(a, "predictor local"); 0 <= i < nl ? i + 1 : err("predictor local $(max(i, 0)) is outside $nl locals"))
	w(s) = println(o, s)
	ld(p, s) = "%$p.$s.ptr = getelementptr inbounds $t, $pt $(s == "q" ? In : W), i32 %$p.$s.index\n%$p.$s = load $t, $pt %$p.$s.ptr, align $al"
	qr(p, j) = "%$p.q.base = mul i32 $R, $F\n%$p.q.index = add i32 %$p.q.base, %$p.$j\n" * ld(p, "q")
	for (op, a) in I
		if op == 0
			f = int(a, "predictor feature"); 0 <= f < F || bad("predictor feature", a)
			rb = nm("row.base."); ix = nm("feature.index."); pp = nm("feature.ptr."); v = nm("feature.")
			w("$rb = mul i32 $R, $F\n$ix = add i32 $rb, $f\n$pp = getelementptr inbounds $t, $pt $In, i32 $ix\n$v = load $t, $pt $pp, align $al"); push!(st, v)
		elseif op == 1; v = nm("row."); w("$v = call $t @recipe.from.u32(i32 $R)"); push!(st, v)
		elseif op == 2; push!(st, L(a, t))
		elseif op == 3; push!(st, lv[loc(a)])
		elseif op == 4; i = loc(a); lv[i] = pop()
		elseif op == 5; push!(st, isempty(st) ? pop() : st[end])
		elseif op <= 9; r = pop(); l = pop(); push!(st, B(o, t, nm(""), ("add", "sub", "mul", "div")[op-5], l, r))
		elseif op == 10; r = pop(); l = pop(); push!(st, G(o, t, nm("greater."), l, r))
		elseif op == 11
			no = pop(); ye = pop(); cd = pop(); ct = nm("condition."); v = nm("choose.")
			w("$ct = call i1 @recipe.one($t $cd, $t $z)\n$v = select i1 $ct, $t $ye, $t $no"); push!(st, v)
		elseif op == 12
			k = int(abs(a), "nearest count"); k <= 0 && bad("nearest count", a); ex = a < 0
			rw = x.parameters ÷ (F + 1); (rw == 0 || rw * (F + 1) != x.parameters) && bad("nearest table width", x.parameters)
			p = "$P.nearest.$q"; q += 1; mx = L(floatmax(), t)
			w("br label %$p.entry\n$p.entry:\nbr label %$p.head\n$p.head:\n%$p.i = phi i32 [ 0, %$p.entry ], [ %$p.i.next, %$p.latch ]")
			for j in 0:k-1, (d, e) in (("d", mx), ("t", z)) w("%$p.$d$j = phi $t [ $e, %$p.entry ], [ %$p.$d$j.new, %$p.latch ]") end
			w("%$p.more = icmp ult i32 %$p.i, $rw\nbr i1 %$p.more, label %$p.distance, label %$p.done\n$p.distance:\nbr label %$p.d.head\n$p.d.head:")
			w("%$p.j = phi i32 [ 0, %$p.distance ], [ %$p.j.next, %$p.d.body ]\n%$p.acc = phi $t [ $z, %$p.distance ], [ %$p.acc.next, %$p.d.body ]")
			w("%$p.d.more = icmp ult i32 %$p.j, $F\nbr i1 %$p.d.more, label %$p.d.body, label %$p.d.done\n$p.d.body:\n" * qr(p, "j"))
			w("%$p.w.base = mul i32 %$p.i, $F\n%$p.w.relative = add i32 %$p.w.base, %$p.j\n%$p.w.index = add i32 %$p.w.relative, $Of\n" * ld(p, "w"))
			w("%$p.diff = call $t @recipe.sub($t %$p.q, $t %$p.w)\n%$p.square = call $t @recipe.mul($t %$p.diff, $t %$p.diff)\n%$p.acc.next = call $t @recipe.add($t %$p.acc, $t %$p.square)")
			w("%$p.j.next = add i32 %$p.j, 1\nbr label %$p.d.head\n$p.d.done:")
			ex && w("%$p.self = icmp eq i32 %$p.i, $R\n%$p.candidate = select i1 %$p.self, $t $mx, $t %$p.acc")
			cd, ct = ex ? "%$p.candidate" : "%$p.acc", "%$p.target"
			w("%$p.target.relative = add i32 $(rw * F), %$p.i\n%$p.target.index = add i32 %$p.target.relative, $Of\n" * ld(p, "target"))
			for j in 0:k-1
				s = "%$p.swap$j"; D, T = "%$p.d$j", "%$p.t$j"
				w("$s = call i1 @recipe.ogt($t $D, $t $cd)\n$D.new = select i1 $s, $t $cd, $t $D\n$T.new = select i1 $s, $t $ct, $t $T\n%$p.carry.d$j = select i1 $s, $t $D, $t $cd\n%$p.carry.t$j = select i1 $s, $t $T, $t $ct")
				cd, ct = "%$p.carry.d$j", "%$p.carry.t$j"
			end
			w("br label %$p.latch\n$p.latch:\n%$p.i.next = add i32 %$p.i, 1\nbr label %$p.head\n$p.done:")
			sm = z
			for j in 0:k-1 sm = B(o, t, "%$p.sum$j", "add", sm, "%$p.t$j") end
			w("%$p.result = call $t @recipe.div($t $sm, $t $(L(Float64(k), t)))"); push!(st, "%$p.result")
		else
			(F == 0 || x.parameters != 3F) && bad("affine table width", x.parameters)
			p = "$P.affine.$q"; q += 1
			w("br label %$p.entry\n$p.entry:\nbr label %$p.head\n$p.head:\n%$p.j = phi i32 [ 0, %$p.entry ], [ %$p.j.next, %$p.body ]\n%$p.acc = phi $t [ $z, %$p.entry ], [ %$p.acc.next, %$p.body ]")
			w("%$p.more = icmp ult i32 %$p.j, $F\nbr i1 %$p.more, label %$p.body, label %$p.done\n$p.body:\n" * qr(p, "j"))
			w("%$p.mean.ptr = getelementptr inbounds $t, $pt $W, i32 %$p.j\n%$p.mean = load $t, $pt %$p.mean.ptr, align $al")
			w("%$p.scale.index = add i32 %$p.j, $F\n" * ld(p, "scale") * "\n%$p.weight.index = add i32 %$p.scale.index, $F\n" * ld(p, "weight"))
			w("%$p.centered = call $t @recipe.sub($t %$p.q, $t %$p.mean)\n%$p.scaled = call $t @recipe.mul($t %$p.centered, $t %$p.scale)\n%$p.term = call $t @recipe.mul($t %$p.scaled, $t %$p.weight)\n%$p.acc.next = call $t @recipe.add($t %$p.acc, $t %$p.term)")
			w("%$p.j.next = add i32 %$p.j, 1\nbr label %$p.head\n$p.done:"); push!(st, "%$p.acc")
		end
	end
	length(st) == 1 || err("predictor program ends at stack depth $(length(st))")
	PredictorForward(String(take!(o)), st[1])
end
# Shared head of emit_normalize / emit_normalize_reverse: row, local, position, group, groups, scale.index under base b; rb = layer row base name.
function nhead(o, b, x, e, rb)
	E, N = x.channels * x.length, x.length
	println(o, "$(b)row = udiv i32 $e, $E\n$(b)local = urem i32 $e, $E\n$(b)position = urem i32 $(b)local, $N")
	x.mode in (MBatch, MEvaluation) ? println(o, "$(b)channel = udiv i32 $(b)local, $N\n$(b)group = add i32 $(b)channel, 0\n$(b)groups = add i32 0, $(x.channels)") :
		println(o, "$rb = mul i32 $(b)row, $N\n$(b)group = add i32 $rb, $(b)position\n$(b)groups = mul i32 $(x.rows), $N")
	println(o, "$(b)scale.index = add i32 $(b)groups, $(b)group")
end
gep(x, n, i) = "$n = getelementptr inbounds $(x.value_type), $(x.pointer_type) $(x.context), i32 $i"
lod(x, n, p=n * ".ptr") = "$n = load $(x.value_type), $(x.pointer_type) $p, align $(x.alignment)"
function Recipe.emit_normalize(x::NormalizeContext, e)
	o = IOBuffer(); b = "%$(x.prefix).normalize."; t = x.value_type; nhead(o, b, x, e, b * "layer.row.base")
	println(o, gep(x, b * "mean.ptr", b * "group"), "\n", gep(x, b * "scale.ptr", b * "scale.index"), "\n", lod(x, b * "mean"), "\n", lod(x, b * "scale"))
	println(o, "$(b)centered = call $t @recipe.sub($t $(x.source_value), $t $(b)mean)\n$(b)value = call $t @recipe.mul($t $(b)centered, $t $(b)scale)")
	NormalizeFragment(String(take!(o)), b * "value")
end
function Recipe.emit_normalize_reverse_stats(x::NormalizeReverseContext, d, ov)
	m = x.mode; m == MEvaluation && return ""
	o = IOBuffer(); p = x.prefix; P = "%$p"; g = "$P.group"; gs = "$P.groups"; it = "$P.items"; N = x.length; t, S, Z, pt, al = x.value_type, x.state_type, x.state_zero, x.pointer_type, x.alignment
	w(s) = println(o, s)
	rl = "mul i32 $(x.rows), $N"
	m == MBatch ? w("$gs = add i32 0, $(x.channels)\n$it = $rl") : w("$gs = $rl\n$it = add i32 0, $(x.channels)")
	w("br label $P.entry\n$p.entry:\nbr label $P.group.loop\n$p.group.loop:\n$g = phi i32 [ %tid, $P.entry ], [ $P.group.next, $P.store ]\n$P.group.more = icmp ult i32 $g, $gs\nbr i1 $P.group.more, label $P.item.loop, label $P.done")
	w("$p.item.loop:\n$P.p = phi i32 [ 0, $P.group.loop ], [ $P.p.next, $P.item.step ]")
	for v in ("sum", "projected") w("$P.$v = phi $S [ $Z, $P.group.loop ], [ $P.$v.next, $P.item.step ]") end
	w("$P.item.more = icmp ult i32 $P.p, $it\nbr i1 $P.item.more, label $P.item.step, label $P.store\n$p.item.step:")
	a, c = m == MBatch ? ("$P.p", g) : (g, "$P.p")
	w("$P.row = udiv i32 $a, $N\n$P.position = urem i32 $a, $N\n$P.row.base = mul i32 $P.row, $(x.channels * N)\n$P.channel.base = mul i32 $c, $N")
	w("$P.local = add i32 $P.channel.base, $P.position\n$P.index = add i32 $P.row.base, $P.local")
	w("$P.delta.ptr = getelementptr inbounds $t, $pt $d, i32 $P.index\n$P.output.ptr = getelementptr inbounds $t, $pt $ov, i32 $P.index")
	w("$P.delta.model = load $t, $pt $P.delta.ptr, align $al\n$P.output.model = load $t, $pt $P.output.ptr, align $al")
	w("$P.delta = call $S @recipe.state.from.model($t $P.delta.model)\n$P.output = call $S @recipe.state.from.model($t $P.output.model)")
	w("$P.sum.next = call $S @recipe.state.add($S $P.sum, $S $(m == MRms ? Z : "$P.delta"))")
	w("$P.projection = call $S @recipe.state.mul($S $P.delta, $S $P.output)\n$P.projected.next = call $S @recipe.state.add($S $P.projected, $S $P.projection)")
	w("$P.p.next = add i32 $P.p, 1\nbr label $P.item.loop\n$p.store:\n$P.items.value = call $S @recipe.state.from.u32(i32 $it)")
	for v in ("sum", "projected") w("$P.$v.mean = call $S @recipe.state.div($S $P.$v, $S $P.items.value)") end
	for v in ("sum", "projected") w("$P.$v.model = call $t @recipe.model.from.state($S $P.$v.mean)") end
	w("$P.sum.base = mul i32 $gs, 2\n$P.projected.base = mul i32 $gs, 3\n$P.sum.index = add i32 $P.sum.base, $g\n$P.projected.index = add i32 $P.projected.base, $g")
	for v in ("sum", "projected") w(gep(x, "$P.$v.ptr", "$P.$v.index")) end
	for v in ("sum", "projected") w("store $t $P.$v.model, $pt $P.$v.ptr, align $al") end
	w("$g.next = add i32 $g, %threads\nbr label $P.group.loop\n$p.done:")
	String(take!(o))
end
function Recipe.emit_normalize_reverse(x::NormalizeReverseContext, e, d, ov)
	o = IOBuffer(); b = "%$(x.prefix).normalize.reverse."; t = x.value_type; nhead(o, b, x, e, b * "row.base")
	println(o, "$(b)sum.base = mul i32 $(b)groups, 2\n$(b)projected.base = mul i32 $(b)groups, 3\n$(b)sum.index = add i32 $(b)sum.base, $(b)group\n$(b)projected.index = add i32 $(b)projected.base, $(b)group")
	for v in ("scale", "sum", "projected") println(o, gep(x, "$b$v.ptr", "$b$v.index")) end
	println(o, lod(x, b * "scale"))
	x.mode == MEvaluation && (println(o, "$(b)fixed = call $t @recipe.mul($t $d, $t $(b)scale)"); return NormalizeReverseFragment(String(take!(o)), b * "fixed"))
	println(o, lod(x, b * "sum"), "\n", lod(x, b * "projected"))
	println(o, "$(b)output.projection = call $t @recipe.mul($t $ov, $t $(b)projected)\n$(b)centered = call $t @recipe.sub($t $d, $t $(b)sum)")
	println(o, "$(b)numerator = call $t @recipe.sub($t $(b)centered, $t $(b)output.projection)\n$(b)contribution = call $t @recipe.mul($t $(b)scale, $t $(b)numerator)")
	NormalizeReverseFragment(String(take!(o)), b * "contribution")
end
end

# ==== IRA ====
@sec IRA begin
# recipe.rs 1951-2521, 3506-4113: NativeLayout, BackendTarget (no CPU), NativeModelIr::from_graph, templates, emit_fixed_primitives. Budget 47,000. Parity: IR text.
end

# ==== QIR ====
@sec QIR begin
# recipe.rs 2522-3505 (mod quantized): QuantOps, dequant_* over HostQuantOps / NativeQuantOps. Budget 36,000. Parity: IR text, host bits.
# QuantOps: Int is UInt64 (host) or an SSA name (IR); Value is Float64 or an SSA name. QuantIntOp/QuantValueOp are the Julia
# functions + - * div rem << >>> & | xor (IR mnemonic from QM). Constant operands may be plain integers in both.
# Uses stubs pointer_type (IRA), native_literal and alignment (IRB). QUANT and IRB build Recipe.QIR.IqLayout(…) etc.,
# HostQuantOps(block bytes, 0-based index) and NativeQuantOps(backend, precision), then call dequant_*(ops, …).
struct HostQuantOps{V<:AbstractVector{UInt8}}; bytes::V; index::Int end
mutable struct NativeQuantOps; globals::String; ir::String; backend::Backend; precision::NativePrecision; next::Int end
NativeQuantOps(b::Backend, p::NativePrecision) = NativeQuantOps("", "", b, p, 0)
"packing ∈ :S :Xs :Xxs"
struct IqLayout; man::Int; exp::Int; sign::Int; packing::Symbol; table_name::String; table::Vector{UInt16} end
struct Iq1Layout; man::Int; exp::Int; sign::Int; medium::Bool; table_name::String; table::Vector{UInt16} end
struct ScalarLayout; sign::Int; exp::Int; man::Int; variant::Int end
struct Iq4Layout; sign::Int; exp::Int; man::Int; xs::Bool; table_name::String; table::Vector{Int8} end
const HQ, NQ = HostQuantOps, NativeQuantOps
const QM = IdDict{Any,String}((+) => "add", (-) => "sub", (*) => "mul", div => "udiv", rem => "urem", (<<) => "shl", (>>>) => "lshr", (&) => "and", (|) => "or", xor => "xor")
qins(q::NQ, s) = (n = "%quant.$(q.next)"; q.next += 1; q.ir *= "$n = $s\n"; n)
qty(q::NQ) = q.precision.model_type
qgep(q::NQ, o) = qins(q, "getelementptr inbounds i8, $(pointer_type(q.backend)) %block, i64 $o")
qx(q::HQ) = UInt64(q.index); qx(::NQ) = "%local"
qi(::HQ, f, l, r) = f(l, UInt64(r)); qi(q::NQ, f, l, r) = qins(q, "$(QM[f]) i64 $l, $r")
"quant_bits"
qb(q, v, s, w) = qi(q, &, qi(q, >>>, v, s), (UInt64(1) << w) - 1)
"equal (==) / less (<)"
qc(::HQ, f, l, r) = UInt64(f(l, r)); qc(q::NQ, f, l, r) = qins(q, "zext i1 $(qins(q, "icmp $(f == (==) ? "eq" : "ult") i64 $l, $r")) to i64")
"select_int, or select_value when v"
qs(::HQ, c, y, n, v=false) = c != 0 ? y : n
qs(q::NQ, c, y, n, v=false) = (t = v ? qty(q) : "i64"; qins(q, "select i1 $(qins(q, "icmp ne i64 $c, 0")), $t $y, $t $n"))
"sign_extend"
qe(::HQ, v, b) = reinterpret(UInt64, reinterpret(Int64, v << (64 - b)) >> (64 - b))
qe(q::NQ, v, b) = qins(q, "sext i$b $(qins(q, "trunc i64 $v to i$b")) to i64")
"load"
ql(q::HQ, b, o) = (r = UInt64(0); for k in 0:b÷8-1; r |= UInt64(q.bytes[o+k+1]) << 8k end; r)
ql(q::NQ, b, o) = (l = qins(q, "load i$b, $(pointer_type(q.backend)) $(qgep(q, o)), align $(b == 8 ? 1 : 2)"); b == 64 ? l : qins(q, "zext i$b $l to i64"))
"half (w=16) / float (w=32)"
qF(q::HQ, o, w) = (x = ql(q, w, o); Float64(w == 16 ? reinterpret(Float16, x % UInt16) : reinterpret(Float32, x % UInt32)))
qF(q::NQ, o, w) = (t = w == 16 ? "half" : "float"; qins(q, "call $(qty(q)) @recipe.from.f$w($t $(qins(q, "load $t, $(pointer_type(q.backend)) $(qgep(q, o)), align $(w ÷ 8)")))"))
"half_bits"
qhb(::HQ, b) = Float64(reinterpret(Float16, b % UInt16))
qhb(q::NQ, b) = qins(q, "call $(qty(q)) @recipe.from.f16(half $(qins(q, "bitcast i16 $(qins(q, "trunc i64 $b to i16")) to half")))")
"table (UInt16 values) / signed_table (Int8 values)"
qt(::HQ, n, v, i) = Int64(v[i+1]) % UInt64
qt(q::NQ, n, v, i) = (s = eltype(v) == Int8; w = s ? 8 : 16; qins(q, "$(s ? 's' : 'z')ext i$w $(qins(q, "load i$w, ptr $(qins(q, "getelementptr inbounds [$(length(v)) x i$w], ptr @recipe_model_$n, i32 0, i64 $i")), align $(w ÷ 8)")) to i64"))
"value_table"
qvt(::HQ, n, v, i) = v[i+1]
function qvt(q::NQ, n, v, i)
	t = qty(q); g = "@recipe_model_$n"
	occursin("$g =", q.globals) || (q.globals *= "$g = private unnamed_addr constant [$(length(v)) x $t] [$(join(("$t $(native_literal(q.precision.model, t, x))" for x in v), ", "))]\n")
	qins(q, "load $t, ptr $(qins(q, "getelementptr inbounds [$(length(v)) x $t], ptr $g, i32 0, i64 $i")), align $(alignment(t))")
end
"number"
qv(::HQ, v, s) = s ? Float64(reinterpret(Int64, v)) : Float64(v)
qv(q::NQ, v, s) = qins(q, "call $(qty(q)) @recipe.from.$(s ? 's' : 'u')32(i32 $(qins(q, "trunc i64 $v to i32")))")
"literal"
qL(::HQ, x) = x; qL(q::NQ, x) = native_literal(q.precision.model, qty(q), x)
"value"
qo(::HQ, f, l, r) = f(l, r); qo(q::NQ, f, l, r) = (t = qty(q); qins(q, "call $t @recipe.$(QM[f])($t $l, $t $r)"))
"signed"
qsg(::HQ, m, s) = s != 0 ? -m : m
qsg(q::NQ, m, s) = (t = qty(q); n = qins(q, "call $t @recipe.neg($t $m)"); qins(q, "select i1 $(qins(q, "icmp ne i64 $s, 0")), $t $n, $t $m"))
"quant_parity_sign"
function qps(q, s, l)
	d = qi(q, &, qi(q, >>>, s, l), 1)
	p = qi(q, xor, s, qi(q, >>>, s, 4)); p = qi(q, xor, p, qi(q, >>>, p, 2)); p = qi(q, xor, p, qi(q, >>>, p, 1)); p = qi(q, &, p, 1)
	qs(q, qc(q, ==, l, 7), p, d)
end
qodd(q, c) = qv(q, qi(q, +, qi(q, *, c, 2), 1), false)
qfac(q, b, o, e) = (f = ql(q, 8, qi(q, +, qi(q, div, b, 2), o)); qb(q, f, qi(q, *, qi(q, rem, b, 2), e), e))
const QUNREACHABLE = "internal error: entered unreachable code"

function Recipe.dequant_iq(q, L::IqLayout)
	x = qx(q); ln = qi(q, rem, x, 8); sc = qF(q, 0, 16); m, p = L.man, L.packing
	if m == 2 && p == :S
		vb = qi(q, div, x, 16); sl = qi(q, div, x, 8); lo = ql(q, 8, qi(q, +, sl, 2))
		h = ql(q, 8, qi(q, +, qi(q, div, sl, 4), 66)); h = qi(q, <<, qb(q, h, qi(q, *, qi(q, rem, sl, 4), 2), 2), 8)
		g = qi(q, |, lo, h); sg = qb(q, ql(q, 8, qi(q, +, sl, 34)), ln, L.sign)
		fc = qfac(q, vb, 74, L.exp); tl, mu, od = ln, 0.25, false
	elseif m == 2 && p == :Xs
		vb = qi(q, div, x, 16); sl = qi(q, div, x, 8)
		w = ql(q, 16, qi(q, +, qi(q, *, sl, 2), 2)); g = qi(q, &, w, 511)
		sg = qps(q, qi(q, >>>, w, 9), ln); fc = qfac(q, vb, 66, L.exp); tl, mu, od = ln, 0.25, false
	elseif m in (2, 3) && p == :Xxs
		vb = qi(q, div, x, 32); gr = qi(q, div, qi(q, rem, x, 32), 8); gb = qi(q, *, vb, 8)
		gg = m == 2 ? gr : (a = qi(q, *, gr, 2); qi(q, +, a, qi(q, div, ln, 4)))
		g = ql(q, 8, qi(q, +, qi(q, +, gb, gg), 2))
		w = ql(q, 32, qi(q, +, qi(q, *, vb, m == 2 ? 8 : 4), m == 2 ? 6 : 66))
		sg = qps(q, qb(q, w, qi(q, *, gr, 7), 7), ln); fc = qb(q, w, 28, L.exp)
		tl = m == 2 ? ln : qi(q, rem, ln, 4); mu, od = m == 2 ? 0.25 : 0.5, false
	elseif m == 3 && p == :S
		vb = qi(q, div, x, 32); gr = qi(q, div, x, 4); lo = ql(q, 8, qi(q, +, gr, 2))
		h = ql(q, 8, qi(q, +, qi(q, div, gr, 8), 66)); h = qi(q, <<, qb(q, h, qi(q, rem, gr, 8), 1), 8)
		g = qi(q, |, lo, h); sg = qb(q, ql(q, 8, qi(q, +, qi(q, div, x, 8), 74)), ln, L.sign)
		fc = qfac(q, vb, 106, L.exp); tl, mu, od = qi(q, rem, ln, 4), 1.0, true
	else
		panic(QUNREACHABLE)
	end
	tw = qt(q, L.table_name, L.table, g)
	ma = qodd(q, qb(q, tw, qi(q, *, tl, m), m))
	ex = od ? qodd(q, fc) : qo(q, +, qv(q, fc, false), qL(q, 0.5))
	s = qo(q, *, qo(q, *, sc, ex), qL(q, mu))
	qsg(q, qo(q, *, s, ma), sg)
end

function Recipe.dequant_iq1(q, L::Iq1Layout)
	x = qx(q); ln = qi(q, rem, x, 8)
	if L.medium
		vb = qi(q, div, x, 16); gr = qi(q, div, qi(q, rem, x, 16), 8); h = ql(q, 8, qi(q, +, vb, 32))
		lo = ql(q, 8, qi(q, +, qi(q, *, vb, 2), gr)); gs = qi(q, *, gr, 4)
		g = qi(q, |, lo, qi(q, <<, qb(q, h, gs, 3), 8)); db = qb(q, h, qi(q, +, gs, 3), L.sign)
		pk = ql(q, 64, 48); s = qb(q, pk, 12, 4)
		for (o, w, k) in ((24, 8, 240), (36, 12, 3840), (48, 16, 61440)); s = qi(q, |, s, qi(q, &, qb(q, pk, o, w), k)) end
		sc = qhb(q, s); sw = qi(q, *, qi(q, div, vb, 4), 16)
		fc = qb(q, pk, qi(q, +, sw, qi(q, *, qi(q, rem, vb, 4), L.exp)), L.exp)
	else
		vb = qi(q, div, x, 32); gr = qi(q, div, qi(q, rem, x, 32), 8); h = ql(q, 16, qi(q, +, qi(q, *, vb, 2), 34))
		lo = ql(q, 8, qi(q, +, qi(q, +, qi(q, *, vb, 4), 2), gr))
		g = qi(q, |, lo, qi(q, <<, qb(q, h, qi(q, *, gr, L.exp), 3), 8))
		db = qb(q, h, 15, L.sign); fc = qb(q, h, 12, L.exp); sc = qF(q, 0, 16)
	end
	tw = qt(q, L.table_name, L.table, g)
	ma = qv(q, qi(q, -, qb(q, tw, qi(q, *, ln, L.man), L.man), 1), true)
	ma = qo(q, +, ma, qs(q, db, qL(q, -0.125), qL(q, 0.125), true))
	qo(q, *, qo(q, *, sc, qodd(q, fc)), ma)
end

function Recipe.dequant_q45k(q, man)
	x = qx(q); sb = qi(q, div, x, 32); wi = qi(q, rem, x, 32)
	pk = ql(q, 8, qi(q, +, qi(q, +, qi(q, *, qi(q, div, sb, 2), 32), wi), man == 4 ? 16 : 48))
	c = qb(q, pk, qi(q, *, qi(q, rem, sb, 2), 4), 4)
	man == 4 || (h = ql(q, 8, qi(q, +, qi(q, rem, qx(q), 32), 16)); c = qi(q, |, c, qi(q, <<, qb(q, h, qi(q, div, sb, 1), 1), 4)))
	ls = qi(q, &, ql(q, 8, qi(q, +, sb, 4)), 63); lm = qi(q, &, ql(q, 8, qi(q, +, sb, 8)), 63)
	hp = ql(q, 8, qi(q, +, sb, 8)); hb = ql(q, 8, sb)
	a = qi(q, &, hp, 15); hs = qi(q, |, a, qi(q, <<, qi(q, >>>, hb, 6), 4))
	hm = ql(q, 8, qi(q, +, sb, 4)); a = qi(q, >>>, hp, 4); hm = qi(q, |, a, qi(q, <<, qi(q, >>>, hm, 6), 4))
	lo = qc(q, <, sb, 4); sc = qs(q, lo, ls, hs); mc = qs(q, lo, lm, hm)
	s = qF(q, 0, 16); mn = qF(q, 2, 16); sc = qv(q, sc, false); mc = qv(q, mc, false); c = qv(q, c, false)
	st = qo(q, *, s, sc); b = qo(q, *, mn, mc)
	qo(q, -, qo(q, *, st, c), b)
end

function Recipe.dequant_q6k(q)
	x = qx(q); ch = qi(q, div, x, 128); cl = qi(q, rem, x, 128); gr = qi(q, div, cl, 32); wi = qi(q, rem, cl, 32)
	a = qi(q, +, wi, qi(q, *, qi(q, &, gr, 1), 32)); lo = ql(q, 8, qi(q, +, qi(q, *, ch, 64), a))
	h = ql(q, 8, qi(q, +, qi(q, +, qi(q, *, ch, 32), wi), 128))
	lb = qb(q, lo, qi(q, *, qi(q, div, gr, 2), 4), 4)
	c = qi(q, -, qi(q, |, lb, qi(q, <<, qb(q, h, qi(q, *, gr, 2), 2), 4)), 32)
	a = qi(q, div, wi, 16); a = qi(q, +, qi(q, *, gr, 2), a)
	f = qe(q, ql(q, 8, qi(q, +, qi(q, +, qi(q, *, ch, 8), a), 192)), 8)
	s = qF(q, 208, 16); f = qv(q, f, true); c = qv(q, c, true)
	qo(q, *, qo(q, *, s, f), c)
end

function Recipe.dequant_scalar(q, L::ScalarLayout)
	x = qx(q); hd = L.variant == 1 ? 4 : 2; m = L.man
	nib(o) = qb(q, ql(q, 8, qi(q, +, qi(q, rem, x, 16), o)), qi(q, *, qi(q, div, x, 16), 4), 4)
	c = m == 4 ? nib(hd) : m == 5 ? (a = nib(hd + 4); h = ql(q, 8, qi(q, +, qi(q, div, x, 8), hd)); qi(q, |, a, qi(q, <<, qb(q, h, qi(q, rem, x, 8), 1), 4))) :
		m == 8 ? ql(q, 8, qi(q, +, x, hd)) : panic(QUNREACHABLE)
	L.exp == 5 || panic(QUNREACHABLE); s = qF(q, 0, 16)
	c = m == 8 ? qv(q, qe(q, c, 8), true) : L.variant == 0 ? qv(q, qi(q, -, c, qi(q, <<, 1, m - L.sign)), true) : qv(q, c, false)
	r = qo(q, *, c, s)
	L.variant == 1 && m != 8 ? qo(q, +, r, qF(q, 2, 16)) : r
end

function Recipe.dequant_q2k(q)
	x = qx(q); o = qi(q, div, x, 16); se = qi(q, div, o, 8); sh = qi(q, *, qi(q, div, qi(q, rem, o, 8), 2), 2)
	hi = qi(q, rem, o, 2); of = qi(q, rem, x, 16)
	md = ql(q, 8, qi(q, +, qi(q, +, qi(q, *, se, 8), sh), hi)); sc = qi(q, &, md, 15); mc = qi(q, >>>, md, 4)
	a = qi(q, *, se, 32); c = ql(q, 8, qi(q, +, qi(q, +, qi(q, +, a, qi(q, *, hi, 16)), of), 16))
	c = qb(q, c, sh, 2); s = qF(q, 80, 16); mn = qF(q, 82, 16)
	sc = qv(q, sc, false); mc = qv(q, mc, false); c = qv(q, c, false)
	a = qo(q, *, qo(q, *, s, sc), c)
	qo(q, -, a, qo(q, *, mn, mc))
end

function Recipe.dequant_q3k(q)
	x = qx(q); b = qi(q, div, x, 16); a = qi(q, -, b, 8); lo = qc(q, <, b, 8)
	ls = ql(q, 8, qi(q, +, qs(q, lo, b, a), 96)); ls = qb(q, ls, qs(q, lo, 0, 4), 4)
	hs = ql(q, 8, qi(q, +, qi(q, rem, b, 4), 104)); hs = qb(q, hs, qi(q, *, qi(q, div, b, 4), 2), 2)
	sc = qi(q, -, qi(q, |, ls, qi(q, <<, hs, 4)), 32)
	a = qi(q, *, qi(q, div, x, 128), 32); wi = qi(q, rem, x, 32)
	c = ql(q, 8, qi(q, +, qi(q, +, a, wi), 32)); c = qb(q, c, qi(q, *, qi(q, div, qi(q, rem, x, 128), 32), 2), 2)
	sg = qb(q, ql(q, 8, wi), qi(q, div, x, 32), 1); c = qi(q, -, c, qs(q, sg, 0, 4))
	s = qF(q, 108, 16); sc = qv(q, sc, true); c = qv(q, c, true)
	qo(q, *, qo(q, *, s, sc), c)
end

Recipe.dequant_q8k(q) = (c = qv(q, qe(q, ql(q, 8, qi(q, +, qx(q), 4)), 8), true); qo(q, *, qF(q, 0, 32), c))

function Recipe.dequant_iq4(q, L::Iq4Layout)
	x = qx(q); s = qF(q, 0, 16); m = L.man
	if L.xs
		b = qi(q, div, x, 32); h = ql(q, 16, 2)
		lo = ql(q, 8, qi(q, +, qi(q, div, b, 2), 4)); lo = qb(q, lo, qi(q, *, qi(q, rem, b, 2), 4), m)
		h = qi(q, <<, qb(q, h, qi(q, *, b, 2), L.sign + 1), m)
		e = qi(q, -, qi(q, |, lo, h), 1 << (L.exp - 1))
		pk = ql(q, 8, qi(q, +, qi(q, +, qi(q, *, b, 16), qi(q, rem, x, 16)), 8))
		c = qb(q, pk, qs(q, qc(q, <, qi(q, rem, x, 32), 16), 0, 4), m)
	else
		pk = ql(q, 8, qi(q, +, qi(q, rem, x, 16), 2)); c = qb(q, pk, qs(q, qc(q, <, x, 16), 0, 4), m); e = 1
	end
	l = qv(q, qt(q, L.table_name, L.table, c), true); e = qv(q, e, true)
	qo(q, *, qo(q, *, s, e), l)
end

function Recipe.dequant_nf4(q, bl, tn, t, sn, s)
	x = qx(q); p = ql(q, 8, qi(q, div, x, 2)); c = qb(q, p, qi(q, *, qi(q, rem, x, 2), 4), 4)
	l = qvt(q, tn, t, c); qo(q, *, l, qvt(q, sn, s, qi(q, div, x, bl)))
end
end

# ==== IRB ====
@sec IRB begin
# recipe.rs 4114-5234: pointers, quantized decoders, model load, emit, loss/seed, AdamW, loss IR, loops. Budget 36,000. Parity: IR text.
# IR builders print to an IO; `i` is Rust's 0-based node index. Loop bodies come last: emit_fixed_loop(io, i, name, n, (io, p) -> …).
# Uses IRA backend_template pointer_type barrier ptr_gep prune_internal_definitions emit_fixed_primitives(m, b, matrix, reverse, training);
# QUANT spec(::StorageFormat) → nothing | s (s.codec s.block), nf4_codebook, Recipe.QUANT.codec_quantization(codec) → q (q.name q.block
# q.stride q.native), Recipe.QUANT.native_table(q.native) → nothing | (name, definition), Recipe.QUANT.native_decode(q.native, ops) → value;
# QIR dequant_nf4, Recipe.QIR.NativeQuantOps(globals, ir, backend, ::NativePrecision, next) with fields globals ir.
kern(b) = b == Amd ? "protected amdgpu_kernel " : "protected ptx_kernel "
const TID = "%tid = call i32 @global_id()\n"
i32c(n, m) = n > typemax(Int32) ? err(m) : n
"Grid-stride loop head: `x.loop` phi over `v` from `a` (block `f`), back edge from `st`, body label `bd`."
lp(x, t, a, f, n; nx="next", st="step", bd="step", v="p") =
	"br label %$x.loop\n$x.loop:\n%$x.$v = phi $t [ $a, %$f ], [ %$x.$nx, %$x.$st ]\n%$x.more = icmp ult $t %$x.$v, $n\nbr i1 %$x.more, label %$x.$bd, label %$x.done\n$x.$bd:\n"
tl(x; t="i32", s="%threads", nx="next", v="p") = "%$x.$nx = add $t %$x.$v, $s\nbr label %$x.loop\n$x.done:\n"
bl(x, l) = "br label %$x.$l\n$x.$l:\n"
hx(v) = "0x" * uppercase(string(reinterpret(UInt64, Float64(v)); base=16, pad=16))
"State calls, `name op args…` per `;`: op sel → select, o* → i1 compare; bare names get `%X.`. Returns the last value."
function dsl(io, X, t, s)
	f(a) = isletter(a[1]) ? "%$X.$a" : a; n = ""
	for l in split(s, ';')
		n, o, a... = split(l)
		print(io, "%$X.$n = ", o == "sel" ? "select i1 $(f(a[1])), $t $(f(a[2])), $t $(f(a[3]))" :
			"call $(o[1] == 'o' ? "i1" : t) @recipe.state.$o($(join(("$t " * f(x) for x in a), ", ")))", "\n")
	end
	"%$X.$n"
end
Recipe.type_literal(t, v) = t == "double" ? hx(v) : t == "float" ? hx(Float32(v)) : isinteger(v) ? string(rs(Int64, v)) : fmtd(v)
Recipe.native_literal(c::Compute, t, v) = t in ("double", "float") ? type_literal(t, v) : t == "half" ? "0xH" * uppercase(string(pack(c, v); base=16, pad=4)) : string(pack(c, v))
Recipe.integer_argument(v, r) = (require(isfinite(v) && isinteger(v) && typemin(Int32) <= v <= typemax(Int32), "native $r is not an integer"); Int32(v))
Recipe.normalize_mode(v) = (i = integer_argument(v, "normalization mode"); 0 <= i <= 3 ? NormalizeMode(i) : err("normalization mode is unsupported"))
Recipe.alignment(t) = t == "double" ? 8 : t in ("float", "i32") ? 4 : t == "i16" ? 2 : 1
Recipe.loss_threshold(c, t) = native_literal(c, t, Float64(MT["huber-threshold"]))
Recipe.accumulate_owned(g, v, t, P, x) = (a = alignment(t); "%$x.prior = load $t, $P $g, align $a\n%$x.sum = call $t @recipe.add($t %$x.prior, $t $v)\nstore $t %$x.sum, $P $g, align $a\n")
foc(p, g, h, o, e) = "probability sigmoid $p;target.class oge $g $h;one.probability sub $o probability;correct.raw sel target.class probability one.probability;correct.low olt correct.raw $e;correct sel correct.low $e correct.raw;incorrect sub $o correct"
function Recipe.emit_loss_value(io, l::LossFunction, c, t, p, g, th)
	L(v) = native_literal(c, t, v); o, e, h, k = L(1.0), L(eps()), L(0.5), l.c
	dsl(io, "loss", t, "difference sub $p $g")
	dsl(io, "loss", t, k <= 1 ? "scaled div difference normalizer;square mul scaled scaled" :
		k == 2 ? "square mul difference difference;absolute abs difference;small ole absolute $th;half.square mul square $h;half.threshold mul $th $h;large.base sub absolute half.threshold;large mul $th large.base;huber sel small half.square large" :
		k == 3 ? "mae abs difference" :
		k == 4 ? (u = L(below_one(c, 1.0 - eps())); "probability.raw sigmoid $p;probability.low olt probability.raw $e;probability.floor sel probability.low $e probability.raw;probability.high ogt probability.floor $u;probability sel probability.high $u probability.floor;log.probability log probability;one.probability sub $o probability;log.one.probability log one.probability;first mul $g log.probability;one.target sub $o $g;second mul one.target log.one.probability;cross.sum add first second;cross neg cross.sum") :
		k == 6 ? foc(p, g, h, o, e) * ";incorrect.square mul incorrect incorrect;log.correct log correct;focal.product mul incorrect.square log.correct;focal neg focal.product" :
		err("native loss $k is unsupported"))
end
function Recipe.emit_loss_gradient(io, l::LossFunction, c, t, p, g, th, lv, rows)
	L(v) = native_literal(c, t, v); z, o, e, h, k = L(0.0), L(1.0), L(eps()), L(0.5), l.c
	dsl(io, "seed", t, "difference sub $p $g"); print(io, "%seed.rows = call $t @recipe.state.from.u32(i32 $rows)\n")
	dsl(io, "seed", t, k == 0 ? "twice add difference difference;mse div twice rows" :
		k == 1 ? "rmse.denominator mul rows $lv;rmse.zero oeq $lv $z;rmse.divided div difference rmse.denominator;rmse sel rmse.zero $z rmse.divided" :
		k == 2 ? "huber.negative.threshold neg $th;huber.low olt difference huber.negative.threshold;huber.high ogt difference $th;huber.lower sel huber.low huber.negative.threshold difference;huber.clamped sel huber.high $th huber.lower;huber div huber.clamped rows" :
		k == 3 ? "mae.negative olt difference $z;mae.positive ogt difference $z;mae.upper sel mae.positive $o $z;mae.sign sel mae.negative $(L(-1.0)) mae.upper;mae div mae.sign rows" :
		k == 4 ? "probability sigmoid $p;cross.difference sub probability $g;cross div cross.difference rows" :
		k == 6 ? foc(p, g, h, o, e) * ";log.correct log correct;focal.first mul $(L(2.0)) incorrect;focal.first.value mul focal.first log.correct;focal.square mul incorrect incorrect;focal.second div focal.square correct;focal.by.correct sub focal.first.value focal.second;focal.sigmoid.derivative mul probability one.probability;focal.negative.direction neg focal.sigmoid.derivative;focal.direction sel target.class focal.sigmoid.derivative focal.negative.direction;focal.chain mul focal.by.correct focal.direction;focal div focal.chain rows" :
		err("native loss $k is unsupported"))
end
function Recipe.emit_pointers(m::NativeModelIr, b, i, p::NodePlan, r::Bool, io::IO)
	x, n, L = "n$i", p.node, m.layout
	g(a, o, s) = (print(io, ptr_gep(b, a, o, "$x.$s")); "%$x.$s")
	s = n.source >= 0 ? g("values", L.values[n.source+1], "source") : "%samples"
	d = n.second >= 0 ? g("values", L.values[n.second+1], "second") : s
	g("values", p.value, "value"); g("contexts", p.context, "context"); r && g("adjoints", p.adjoint, "delta")
	g("weights", checked_mul(n.offset, bytes(m.precision.model), "native parameter offset"), "weights")
	a = r && n.source >= 0 ? g("adjoints", L.adjoints[n.source+1], "source.adjoint") : "%input_adjoint"
	ModelPointers(s, d, "%$x.value", "%$x.context", "%$x.delta", "%$x.weights", a, r && n.second >= 0 ? g("adjoints", L.adjoints[n.second+1], "second.adjoint") : a)
end
"Stored weight → (spec, quantization)."
qf(s) = (p = spec(s.format); p === nothing && err("native quantized format $(Int(s.format.code)) is unavailable"); (p, Recipe.QUANT.codec_quantization(p.codec)))
nf(q) = q.name == "q4_nf"
nfc(s) = nf4_codebook(s.codebook, s.count, length(s.bytes))
function qdef(io, m, b, nm, h, dec)
	o = Recipe.QIR.NativeQuantOps("", "", b, m.precision, 0); r = dec(o); T = m.precision.model_type
	print(io, o.globals, "define internal $T @recipe_model_quantized_$nm($(pointer_type(b)) %matrix, i32 %row, i32 %column, i32 %columns) #1 {\nentry:\n", h, o.ir, "ret $T $r\n}\n")
end
function qdecs(m, b)
	io, seen, tabs, P = IOBuffer(), [], [], pointer_type(b)
	for (i, p) in enumerate(m.plans)
		s = p.stored; s === nothing && continue
		c, q = qf(s)
		if nf(q)
			k, tb, sc = nfc(s); x = "q4_nf_n$(i-1)"
			qdef(io, m, b, x, "%block = getelementptr inbounds i8, $P %matrix, i32 0\n%local = zext i32 %column to i64\n", o -> dequant_nf4(o, k, x * "_table", tb, x * "_scales", sc))
		elseif c.codec ∉ seen
			t = Recipe.QUANT.native_table(q.native); k = q.block
			t === nothing || t[1] in tabs || (print(io, t[2]); push!(tabs, t[1]))
			qdef(io, m, b, q.name, "%blocks = udiv i32 %columns, $k\n%row.base = mul i32 %row, %blocks\n%block.local = udiv i32 %column, $k\n%block.index = add i32 %row.base, %block.local\n%block.offset = mul i32 %block.index, $(q.stride)\n%block = getelementptr inbounds i8, $P %matrix, i32 %block.offset\n%local.i32 = urem i32 %column, $k\n%local = zext i32 %local.i32 to i64\n", o -> Recipe.QUANT.native_decode(q.native, o))
			push!(seen, c.codec)
		end
	end
	String(take!(io))
end
function mload(m, b)
	m.storage_bytes == 0 && return ""
	P, T, f, io = pointer_type(b), m.precision.model_type, "entry", IOBuffer()
	print(io, "define $(kern(b))void @recipe_model_load($P %weights, $P %storage, i32 %threads) #0 {\nentry:\n", TID)
	for (i, p) in enumerate(m.plans)
		s = p.stored; s === nothing && continue
		c, q = qf(s); x = "load.n$(i-1)"
		nm, k = nf(q) ? ("$(q.name)_n$(i-1)", nfc(s)[1]) : (q.name, c.block)
		n = i32c(s.count, "native quantized weight count exceeds i32"); w = i32c(cld(n, k) * k, "native quantized block count exceeds i32")
		print(io, lp(x, "i32", "%tid", f, n), "%$x.storage = getelementptr i8, $P %storage, i32 $(p.storage_offset)\n%$x.index = add i32 %$x.p, $(p.node.offset)\n%$x.weights = getelementptr $T, $P %weights, i32 %$x.index\n%$x.value = call $T @recipe_model_quantized_$nm($P %$x.storage, i32 0, i32 %$x.p, i32 $w)\nstore $T %$x.value, $P %$x.weights, align $(alignment(T))\n", tl(x), barrier(b))
		f = "$x.done"
	end
	print(io, "ret void\n}\n"); String(take!(io))
end
"NativeModelIr::emit(backend, matrix, loss) → module IR."
function Recipe.emit_model(m::NativeModelIr, b, mx, l::LossFunction)
	s = m.schedule
	t = foldl((t, (k, v)) -> replace(t, "RECIPE_$k" => string(v)), ("WORKGROUP_SIZE" => s.block, "REGISTER_M" => s.register_m, "REGISTER_N" => s.register_n,
		"REGISTER_COUNT" => s.register_count, "FRAGMENT_K" => s.fragment_k, "CHUNK_K" => s.chunk_k, "CHUNK_VALUES" => s.chunk_values,
		"CHUNK_BIAS_VALUES" => s.chunk_bias_values, "SCRATCH_ROW_MASK" => NATIVE_SCRATCH_ROW_VALUES - 1, "SCRATCH_ROW_CLEAR" => -NATIVE_SCRATCH_ROW_VALUES,
		"GRADIENT_SCRATCH_BASE" => s.scratch_base); init=backend_template(b, m.precision, mx))
	t *= qdecs(m, b); t *= mload(m, b); x = mx !== nothing
	fi, ft, rv = (emit_fixed_primitives(m, b, x, r, u) for (r, u) in ((false, false), (false, true), (true, false)))
	prune_internal_definitions(t * kernels(m, b, l, fi, ft, rv))
end
clr(P, a, n, l, f) = (x = "clear.$l"; "%$x.start = zext i32 %tid to i64\n%$x.stride = zext i32 %threads to i64\n" * lp(x, "i64", "%$x.start", f, n) *
	"%$x.ptr = getelementptr i8, $P %$a, i64 %$x.p\nstore i8 0, $P %$x.ptr, align 1\n" * tl(x; t="i64", s="%$x.stride"))
"Forward bodies, forward kernel and epoch kernel around the emitted primitives (inference fi, training ft, reverse rv)."
function kernels(m, b, l, fi, ft, rv)
	pr = m.precision; P, M, S, B = pointer_type(b), pr.model_type, pr.state_type, bytes(pr.model)
	fa = "$P %samples, $P %weights, $P %values, $P %contexts, i32 %rows, i32 %threads"
	h(n) = "define internal void @recipe_model_$(n)_forward_body($fa) #1 {\nentry:\n$TID"
	gb = checked_mul(length(m.graph.parameters), B, "native gradient clear bytes")
	ib = checked_mul(checked_mul(m.rows, elements(m.graph.input), "native input clear elements"), B, "native input clear bytes")
	ea = join([["$P %$a" for a in split("samples targets weights frozen moments variances gradient metrics input_adjoint values contexts adjoints")]
		"i32 %rows"; "i32 %threads"; ["$S %$a" for a in split("rate beta1 beta2 beta1.power beta2.power epsilon decay")]; "i32 %step"], ", ")
	io = IOBuffer()
	print(io, h("inference"), fi, "ret void\n}\n", h("training"), ft, "ret void\n}\n", "define $(kern(b))void @recipe_model_forward($fa) #0 {\nentry:\ncall void @recipe_model_inference_forward_body($fa)\nret void\n}\n",
		"define $(kern(b))void @recipe_model_epoch($ea) #0 {\nentry:\n$TID", clr(P, "gradient", gb, "gradient", "entry"), clr(P, "adjoints", m.layout.adjoints_bytes, "adjoints", "clear.gradient.done"),
		clr(P, "input_adjoint", ib, "input", "clear.adjoints.done"), barrier(b), "\ncall void @recipe_model_training_forward_body($fa)\n\n")
	seed(io, m, b, l, M, pr.state, S, P, alignment(M), alignment(S)); print(io, barrier(b), rv)
	adamw(io, m, M, pr.state, S, P, alignment(M), alignment(S)); print(io, "ret void\n}\n")
	String(take!(io))
end
fm(M, S, P, ma, a, x) = "%$x.model = load $M, $P %$x.ptr, align $ma\n%$a = call $S @recipe.state.from.model($M %$x.model)\n"
function seed(io, m, b, l, M, SP, S, P, ma, sa)
	n = checked_mul(m.rows, elements(m.graph.output), "native loss items")
	isempty(m.plans) && err("native model has no output node")
	q, z, k = m.plans[end], native_literal(SP, S, 0.0), l.c
	ld(x, a) = "%$x.$a.ptr = getelementptr $M, $P %$(a == "target" ? "targets" : "prediction"), i32 %$x.p\n" * fm(M, S, P, ma, "$x.$a", "$x.$a")
	print(io, "%prediction.base = getelementptr i8, $P %values, i32 $(q.value)\n%prediction = bitcast $P %prediction.base to $P\n%metric.ptr = getelementptr $S, $P %metrics, i32 0\n%loss.leader = icmp eq i32 %tid, 0\nbr i1 %loss.leader, label %loss.entry, label %loss.wait\nloss.entry:\n%loss.items = call $S @recipe.state.from.u32(i32 $n)\n",
		k <= 1 ? "%loss.normalizer = call $S @recipe.state.sqrt($S %loss.items)\n" : "",
		"br label %loss.step\nloss.step:\n%loss.p = phi i32 [ 0, %loss.entry ], [ %loss.next, %loss.item ]\n%loss.mean = phi $S [ $z, %loss.entry ], [ %loss.mean.next, %loss.item ]\n%loss.more = icmp ult i32 %loss.p, $n\nbr i1 %loss.more, label %loss.item, label %loss.store\nloss.item:\n",
		ld("loss", "prediction"), ld("loss", "target"))
	th = loss_threshold(SP, S); v = emit_loss_value(io, l, SP, S, "%loss.prediction", "%loss.target", th)
	k > 1 && (v = dsl(io, "loss", S, "contribution div $v items"))
	print(io, "%loss.mean.next = call $S @recipe.state.add($S %loss.mean, $S $v)\n%loss.next = add i32 %loss.p, 1\nbr label %loss.step\nloss.store:\n%loss.value = call $S @recipe.state.",
		k == 1 ? "sqrt($S %loss.mean" : "add($S %loss.mean, $S $z", ")\nstore $S %loss.value, $P %metric.ptr, align $sa\nbr label %loss.wait\nloss.wait:\n")
	k == 1 && print(io, barrier(b), "%loss.value.shared = load $S, $P %metric.ptr, align $sa\n")
	print(io, "%adjoint.base = getelementptr i8, $P %adjoints, i32 $(q.adjoint)\n%adjoint = bitcast $P %adjoint.base to $P\n", lp("seed", "i32", "%tid", "loss.wait", n), ld("seed", "pred"), ld("seed", "target"))
	g = emit_loss_gradient(io, l, SP, S, "%seed.pred", "%seed.target", th, k == 1 ? "%loss.value.shared" : z, string(n))
	print(io, "%seed.model = call $M @recipe.model.from.state($S $g)\n%seed.ptr = getelementptr $M, $P %adjoint, i32 %seed.p\nstore $M %seed.model, $P %seed.ptr, align $ma\n", tl("seed"))
end
function adamw(io, m, M, SP, S, P, ma, sa)
	n = i32c(length(m.graph.parameters), "native parameter count exceeds i32")
	o, x = native_literal(SP, S, 1.0), "optimizer"
	print(io, bl(x, "entry"), "%$x.base = add i32 0, %tid\n", lp(x, "i32", "%$x.base", "$x.entry", n; st="advance"),
		("%$x.$a.ptr = getelementptr $t, $P %$c, i32 %$x.p\n" for (a, t, c) in (("frozen", "i8", "frozen"), ("gradient", M, "gradient"), ("moment", S, "moments"), ("variance", S, "variances"), ("weight", M, "weights")))...,
		"%$x.frozen.value = load i8, $P %$x.frozen.ptr, align 1\n%$x.is.frozen = icmp ne i8 %$x.frozen.value, 0\nbr i1 %$x.is.frozen, label %$x.advance, label %$x.update\n$x.update:\n",
		fm(M, S, P, ma, "$x.gradient.value", "$x.gradient"), "%$x.moment.old = load $S, $P %$x.moment.ptr, align $sa\n%$x.variance.old = load $S, $P %$x.variance.ptr, align $sa\n", fm(M, S, P, ma, "$x.weight.value", "$x.weight"))
	dsl(io, x, S, "one.beta1 sub $o %beta1;one.beta2 sub $o %beta2;moment.part mul %beta1 moment.old;gradient.part mul one.beta1 gradient.value;moment.new add moment.part gradient.part;gradient.square mul gradient.value gradient.value;variance.part mul %beta2 variance.old;gradient.variance mul one.beta2 gradient.square;variance.new add variance.part gradient.variance")
	print(io, "store $S %$x.moment.new, $P %$x.moment.ptr, align $sa\nstore $S %$x.variance.new, $P %$x.variance.ptr, align $sa\n")
	dsl(io, x, S, "m.correct sub $o %beta1.power;v.correct sub $o %beta2.power;m.hat div moment.new m.correct;v.hat div variance.new v.correct;root sqrt v.hat;denominator add root %epsilon;direction div m.hat denominator;decay mul %decay weight.value;total add direction decay;change mul %rate total;next.state sub weight.value change")
	print(io, "%$x.next.weight = call $M @recipe.model.from.state($S %$x.next.state)\nstore $M %$x.next.weight, $P %$x.weight.ptr, align $ma\n", bl(x, "advance"), tl(x))
end
function Recipe.emit_partitioned_loop(io::IO, i, nm, s::PartitionedLoop, body)
	x, t, P, z, G = "n$i.$nm.partition", s.value_type, s.pointer_type, s.zero, s.gradients
	require(s.partitions != 0 && s.columns != 0, "native partitioned loop is empty")
	require(all(g[1] < s.columns for g in G), "native partitioned loop parameter is out of range")
	N(v, r) = i32c(v, "$r exceeds i32")
	w, e = N(s.count ÷ s.partitions, "native partition span"), N(s.count % s.partitions, "native partition remainder")
	np, nc, a = N(s.partitions, "native partition count"), N(s.columns, "native partition columns"), alignment(t)
	print(io, bl(x, "entry"), lp(x, "i32", "%tid", "$x.entry", np; nx="advance", bd="body", v="t"), "%$x.t.plus = add i32 %$x.t, 1\n",
		("%$x.$k.short = icmp ult i32 %$x.$v, $e\n%$x.$k.extra = select i1 %$x.$k.short, i32 %$x.$v, i32 $e\n%$x.$k.whole = mul i32 %$x.$v, $w\n%$x.$k = add i32 %$x.$k.whole, %$x.$k.extra\n" for (k, v) in (("first", "t"), ("limit", "t.plus")))...,
		"%$x.row = mul i32 %$x.t, $nc\nbr label %$x.inner\n$x.inner:\n%$x.p = phi i32 [ %$x.first, %$x.body ], [ %$x.p.next, %$x.fold ]\n",
		("%$x.sum.$q = phi $t [ $z, %$x.body ], [ %$x.sum.$q.next, %$x.fold ]\n" for (q, _) in G)...,
		"%$x.inner.more = icmp ult i32 %$x.p, %$x.limit\nbr i1 %$x.inner.more, label %$x.inner.body, label %$x.store\n$x.inner.body:\n")
	body(io, "%$x.p")
	print(io, bl(x, "fold"), ("%$x.sum.$q.next = call $t @recipe.add($t %$x.sum.$q, $t $v)\n" for (q, v) in G)..., "%$x.p.next = add i32 %$x.p, 1\nbr label %$x.inner\n$x.store:\n")
	for c in 0:nc-1
		j = findfirst(g -> g[1] == c, G)
		print(io, "%$x.index.$c = add i32 %$x.row, $c\n%$x.column.$c = getelementptr inbounds $t, $P $(s.scratch), i32 %$x.index.$c\nstore $t $(j === nothing ? z : "%$x.sum.$(G[j][1])"), $P %$x.column.$c, align $a\n")
	end
	print(io, bl(x, "step"), tl(x; nx="advance", v="t"))
end
function Recipe.emit_fixed_loop(io::IO, i, nm, n, body)
	x = "n$i.$nm"; i32c(n, "native $nm loop count exceeds i32")
	print(io, bl(x, "entry"), lp(x, "i32", "%tid", "$x.entry", n; bd="body")); body(io, "%$x.p"); print(io, bl(x, "step"), tl(x))
end
end

# ==== TOOL ====
@sec TOOL begin
# recipe.rs 5235-5606, 14872-15439: artifact cache, clang/llc calls (no CPU), compile_model, tiles, geometry. Budget 26,000. Parity: commands, tiles.
# Calls stubs validate_target artifact_extension native_model_ir emit_model loss_name narrow integer_argument, and
# layout_storage(::NativeModelIr) for Rust NativeModelIr::storage. u32 math runs in Int128, usize math in UInt64 (release
# build: next_multiple_of wraps); u32 results are UInt32. Resources = (shared, max_block) and Geometry = (groups, block)
# NamedTuples; Rust Geometry::threads is Recipe.TOOL.gthreads. compile_native_artifact(…; x) takes the runner (Cmd, role, key) → stderr.
const SERIAL = Threads.Atomic{Int}(0)
W(x) = Int128(x)
U(x) = UInt64(x)
u(x, m) = x > 0xffffffff ? err(m) : Int(x)
cm(a, b, r) = ((p, o) = Base.mul_with_overflow(U(a), U(b)); o ? err("$r overflows") : p)
ca(a, b, r) = ((p, o) = Base.add_with_overflow(U(a), U(b)); o ? err("$r overflows") : p)
nw(v, r) = narrow(Int(min(U(v), U(typemax(Int)))), r)
ioe(e) = e isa Base.IOError ? (c = -e.code; "$(Libc.strerror(c)) (os error $c)") : e isa SystemError ? "$(Libc.strerror(e.errnum)) (os error $(e.errnum))" : sprint(showerror, e)
io(f, m) = try f() catch e; e isa RecipeError ? rethrow() : err("$m: $(ioe(e))") end
mr(k, m) = (v = get(MR, k, nothing); v === nothing ? err(m) : string(v))

function Recipe.native_artifact_directory(k)
	require(!isempty(k) && k ∉ (".", "..") && !occursin('/', k) && !occursin('\\', k), "native artifact key is not a single path component")
	h = get(ENV, "HOME", nothing); h === nothing && err("home directory is absent")
	joinpath(h, ".cache", "recipe", "native", k)
end
"FNV-1a over (u64 LE length, bytes) of the version tag, the target label and the IR."
function Recipe.native_artifact_key(t::BackendTarget, ir)
	h = 0xcbf29ce484222325
	for p in ("recipe-native-v2", t.architecture, ir), b in Iterators.flatten((reinterpret(UInt8, [htol(U(ncodeunits(p)))]), codeunits(p)))
		h = (h ⊻ b) * 0x00000100000001b3
	end
	"recipe-native-" * string(h, base=16, pad=16)
end
"Rust `{:?}` of a Command."
cq(c::Cmd) = join(fmts.(c.exec), ' ')
lossy(b) = (s = String(b); isvalid(s) ? s : map(c -> isvalid(c) ? c : '�', s))
"Run a compiler; return its trimmed diagnostic stream (resource remarks arrive there)."
function ncmd(c::Cmd, r, k)
	debug("native compiler key=$k role=$r command=$(cq(c))")
	e = IOBuffer()
	p = try run(pipeline(ignorestatus(c); stdin=devnull, stdout=devnull, stderr=e)) catch x; err("cannot start $r: $(ioe(x))") end
	d = String(strip(lossy(take!(e))))
	success(p) ? d : err("$r failed: $d")
end
"`occupancy` is resident waves per SIMD; zero means the cooperative grid could never complete."
mutable struct KernelResources; name::String; registers::UInt32; scalars::UInt32; occupancy::UInt32 end
const KF = Dict("VGPRs" => :registers, "TotalSGPRs" => :scalars, "Occupancy [waves/SIMD]" => :occupancy)
pu(v) = UInt32(occursin(r"^\+?[0-9]+\z", v) ? something(tryparse(UInt32, lstrip(v, '+')), 0) : 0)
"Parse `-Rpass-analysis=kernel-resource-usage` remarks; unrecognised text yields no entries."
function Recipe.kernel_resources(d::AbstractString)
	f = KernelResources[]
	for l in split(d, '\n')
		l = chopsuffix(l, "\r"); occursin("kernel-resource-usage", l) || continue
		i = findlast(" [-", l); b = i === nothing ? l : l[1:prevind(l, first(i))]
		j = findlast(':', b); j === nothing && continue
		h, v = b[1:prevind(b, j)], String(strip(b[j+1:end])); a = strip(h[something(findlast(':', h), 0)+1:end])
		a == "Function Name" ? push!(f, KernelResources(v, 0, 0, 0)) :
			(s = get(KF, a, nothing)) !== nothing && !isempty(f) && setfield!(f[end], s, pu(v))
	end
	f
end
Recipe.native_amd_compiler() = mr("hsa-compiler", "AMD native compiler is unavailable")
Recipe.native_nvidia_compiler() = mr("nvidia-compiler", "NVIDIA native compiler is unavailable")
Recipe.native_amd_library(n) = mr("hsa-$n-library", "AMD native $n library is unavailable")
const LB = ("-Xclang", "-mlink-builtin-bitcode", "-Xclang")
function Recipe.compile_native_artifact(t::BackendTarget, s, o, bc, k; x=ncmd)
	a = t.architecture
	if t.backend == Amd
		# The resource remarks are the only route to the kernel's register allocation, which decides residency.
		c = [native_amd_compiler(), "-target", "amdgcn-amd-amdhsa", "-mcpu=$a", "-O3", "-nogpulib", "-Rpass-analysis=kernel-resource-usage"]
		for n in ("device", "clock", "abi", "finite", "math") push!(c, LB..., native_amd_library(n)) end
		d = mr("hsa-device-library-directory", "AMD native device library directory is unavailable")
		push!(c, LB..., joinpath(d, "oclc_isa_version_$(replace(a, r"^(gfx)*" => "")).bc"), s, "-o", o)
		return kernel_resources(x(Cmd(c), "AMD LLVM IR compiler", k))
	end
	c = native_nvidia_compiler(); v = mr("nvidia-device-library", "NVIDIA native device library is unavailable")
	bc === nothing && err("NVIDIA bitcode path is absent")
	p = "+" * mr("nvidia-ptx", "NVIDIA PTX version is unavailable")
	x(Cmd([c, "-target", "nvptx64-nvidia-cuda", "-march=$a", "-O2", "-emit-llvm", "-c", "-x", "ir", s, LB..., v, "-o", bc]), "NVIDIA LLVM IR compiler", k)
	# clang stamps its newest PTX ISA, so llc pins the configured one and every driver at or above it JIT-loads the artifact.
	g = mr("nvidia-ptx-generator", "NVIDIA PTX generator is unavailable")
	x(Cmd([g, "-march=nvptx64", "-mcpu=$a", "-mattr=$p", "-O2", bc, "-o", o]), "NVIDIA PTX generator", k)
	io(() -> write(o, push!(read(o), 0x00)), "cannot terminate native PTX artifact")
	KernelResources[]
end
function Recipe.compile_model(t::BackendTarget, g, p::Compute, l, rows, sc)
	validate_target(t)
	m = native_model_ir(g, rows, p, sc); a = t.architecture; e = artifact_extension(t)
	x = t.backend == Amd && m.schedule.matrix ? (startswith(a, "gfx11") ? Gfx11 : startswith(a, "gfx12") ? Gfx12 : nothing) : nothing
	ir = emit_model(m, t.backend, x, l)
	k = native_artifact_key(t, ir); d = native_artifact_directory(k)
	io(() -> mkpath(d), "cannot create native artifact directory")
	f = joinpath(d, "artifact.$e"); h = isfile(f)
	debug("native artifact key=$k target=$a arithmetic=$(label(m.precision.model)) loss=$(loss_name(l)) rows=$rows cache=$(h ? "hit" : "miss") path=$f")
	if !h
		st = joinpath(d, ".recipe-native-$(getpid())-$(Threads.atomic_add!(SERIAL, 1))")
		s, o, b = "$st.ll", "$st.$e", t.backend == Nvidia ? "$st.bc" : nothing
		try
			io(() -> write(s, ir), "cannot write native LLVM IR")
			debug("native source key=$k path=$s")
			# The cached artifact hides the compiler's view of the kernel, so residency is checked only here.
			for r in compile_native_artifact(t, s, o, b, k)
				debug("native kernel $(r.name) registers=$(r.registers) scalars=$(r.scalars) occupancy=$(r.occupancy) waves per SIMD")
				require(r.occupancy != 0, "native kernel $(r.name) cannot be resident at any workgroup width")
			end
			io(() -> Base.Filesystem.rename(o, f), "cannot publish native artifact $f")
		finally
			for q in (s, o, b) q === nothing || try rm(q; force=true) catch end end
		end
	end
	r = io(() -> read(f), "cannot read native artifact $f")
	require(!isempty(r), "native artifact $f is empty")
	NativeArtifact(t, m.layout, m.precision, r, f, layout_storage(m))
end

function shape1(n::Node, rows)
	I, O = n.input, n.output
	if n.op == PContraction
		sp = max(Int(integer_argument(n.argument[1], "native contraction kernel")), 1)
		w = cm(I.channels, sp, "native contraction window"); r = cm(rows, O.length, "native contraction output rows")
		d = ((r, O.channels, w), (w, O.channels, r), (cm(rows, I.length, "native contraction input rows"), I.channels,
			cm(O.channels, sp, "native contraction previous terms")), n.parameters)
	elseif n.op == PScan
		r = cm(rows, I.length, "native scan projection rows")
		d = ((r, O.channels, I.channels), (I.channels, O.channels, r), (r, I.channels, O.channels),
			cm(I.channels, O.channels, "native scan projection parameters"))
	else
		return nothing
	end
	e(x, s) = Tile((nw(v, "native $s contraction $c") % UInt32 for (v, c) in zip(x, "MNK"))...)
	NativeContractionShapes(e(d[1], "forward"), e(d[2], "gradient"), e(d[3], "previous"), d[4] % Int)
end
Recipe.native_contraction_shapes(g, rows) = Union{Nothing,NativeContractionShapes}[shape1(n, rows) for n in g.nodes]
function Recipe.native_attention_shared_values(e::Tile, full::Bool)
	m, n, k = W(e.m), W(e.n), W(e.k)
	q = u(m * k, "native attention query tile overflows"); y = u(n * k, "native attention key tile overflows")
	p = u(m * n, "native attention pair tile overflows"); s = "native attention shared values overflow"
	f, a, b, x = u(2q + 2y + 2p + 3m, s), u(3q + 2y + 2p + m, s), u(2q + 4y + 2p + m, s), u(4q + 2m * m + m, s)
	UInt32(max(f, a, b, full ? x : 0))
end
function Recipe.native_attention_tile(l, w, sv, qt)
	require(l != 0 && w != 0 && sv != 0 && qt != 0, "native attention tile inputs are empty")
	l, w, sv = Int(l), Int(w), Int(sv); q = min(l, Int(qt))
	while true
		v = W(q) * w; ff, fk, gf, gk, kf, kk = 2v + 3q, 2(w + q), 3v + q, 2w + 2q, 2v + q, 4w + 2q
		u(max(ff, fk, gf, gk, kf, kk), "native attention tile overflows")
		y = min(max(sv - ff, 0) ÷ fk, max(sv - gf, 0) ÷ gk, max(sv - kf, 0) ÷ kk)
		x = u(4v + 2W(q)^2 + q, "native attention matrix tile overflows")
		y != 0 && (q != l || x <= sv) && return Tile(q, min(y, l), w)
		(q -= 1) == 0 && err("native attention tile does not fit the device")
	end
end
function att1(n::Node, sv, qt)
	n.op != PAttention && return nothing
	h = integer_argument(n.argument[1], "native attention heads") % UInt32
	c = narrow(n.output.channels, "native attention channels") % UInt32; l = narrow(n.output.length, "native attention length") % UInt32
	require(c % h == 0, "native attention head partition is invalid")
	native_attention_tile(l, c ÷ h, sv, qt)
end
Recipe.native_attention_tiles(g, sv, qt) = Union{Nothing,Tile}[att1(n, sv, qt) for n in g.nodes]
Recipe.native_tiles(t, w, r) = ((t, w) = (U(t), U(w)); require(t != 0 && w != 0, "$r is empty"); v = ca(t ÷ w, t % w != 0, r); v > typemax(Int) ? v : Int(v))
"Chunk partials the k lanes of one job exchange, in model-sized elements (state values × ratio) per chunk."
function Recipe.native_contraction_partial_per_chunk(m, n, rm, rn, b, ra)
	m, n, rm, rn, b, ra = Int.((m, n, rm, rn, b, ra))
	o = u(W(max(m ÷ rm, 1)) * max(n ÷ rn, 1), "native contraction lane count overflows")
	r = u(W(rm) * rn, "native contraction register tile overflows"); P = "native contraction partial region overflows"
	s = W(min(o, max(b ÷ 2, 1))) * r; c = W(max(n ÷ rn, 1)) * rn; u(s, P); u(c, P); u(s + c, P)
	UInt32(u((s + c) * ra, P))
end
"Staged operands and the chunk partials share local memory; a tile too wide for one chunk narrows M, then N lanes."
function Recipe.native_contraction_tile(L::Tile, rm, rn, b, sv, fr, ra, mx::Bool)
	rm, rn, b, sv, fr, ra = Int.((rm, rn, b, sv, fr, ra)); Lm, Ln, Lk = Int(L.m), Int(L.n), Int(L.k)
	require(rm != 0 && rn != 0 && b != 0 && fr != 0 && ra != 0, "native contraction tile inputs are empty")
	if mx
		v = b ÷ 32; require(v != 0, "native matrix contraction has no wave")
		m = u(W(v) * 16, "native matrix contraction M tile overflows"); n = max(b ÷ 2, 32)
		o = sv ÷ u(W(m) + n, "native matrix contraction tile width overflows")
		k = min(u(W(cld(Lk, fr)) * fr, "native matrix contraction K tile overflows"), o - o % fr)
		require(k != 0, "native matrix contraction tile does not fit the device")
		return Tile(m, n, k)
	end
	ln = min(cld(Ln, rn), max(isqrt(b), 1)); wm = cld(Lm, rm); lm = min(wm, b ÷ ln)
	while true
		m = u(W(lm) * rm, "native contraction M tile overflows"); n = u(W(ln) * rn, "native contraction N tile overflows")
		sk = sv ÷ u(W(m) + n, "native contraction tile width overflows")
		o = min(sk, u(W(sv ÷ Int(native_contraction_partial_per_chunk(m, n, rm, rn, b, ra))) * fr, "native contraction partial K overflows"))
		# Whole chunks per multi-tile walk; a walk staged in one tile keeps its exact length.
		o >= Lk && return Tile(m, n, Lk)
		o >= fr && return Tile(m, n, o - o % fr)
		if lm > 1
			lm -= 1
		else
			ln > 1 || err("native contraction tile does not fit the device"); ln -= 1; lm = min(wm, b ÷ ln)
		end
	end
end
function Recipe.native_contraction_shared_values(e::Tile, rm, rn, b, fr, ra, mx::Bool)
	t = W(e.m) + e.n; M = "native contraction shared values overflow"; u(t, M); s = u(t * e.k, M)
	mx && return UInt32(s)
	c = cld(Int(e.k), Int(fr)); p = native_contraction_partial_per_chunk(e.m, e.n, rm, rn, b, ra)
	UInt32(max(s, u(W(c) * p, "native contraction partial region overflows")))
end
"Gradient values plus split-K scratch: one row per K partition, rows aligned to NATIVE_SCRATCH_ROW_VALUES."
function Recipe.native_gradient_values(P, cs)
	S = U(NATIVE_SCRATCH_ROW_VALUES); a(x) = (x = U(x); x % S == 0 ? x : x + (S - x % S)); z = U(0)
	for c in cs
		c === nothing && continue
		g, h = c.gradient_shape, c.gradient
		sp = max(min(cld(U(g.k), min(NATIVE_SPLIT_SPAN, NATIVE_MATRIX_SPLIT_SPAN)), NATIVE_K_PARTITIONS), 1)
		j = cm(native_tiles(g.m, h.m, "native split-K M tiles"), native_tiles(g.n, h.n, "native split-K N tiles"), "native split-K jobs")
		nw(cm(j, sp, "native split-K tasks"), "native split-K tasks")
		sp > 1 && (z = max(z, cm(sp, a(c.parameters), "native split-K scratch")))
	end
	v = ca(a(P), z, "native gradient and split-K scratch"); nw(v, "native gradient and split-K scratch"); Int(v)
end
gthreads(g) = (t = W(g.groups) * g.block; t == 0 || t > 0xffffffff ? err("GPU launch size overflows") : UInt32(t))
G(c, b) = (groups=UInt32(c), block=UInt32(b))
function Recipe.geometry(cus, wave, wg, lds, gpc, r)
	require(wave != 0 && wave <= wg && wave <= r.max_block, "GPU wave exceeds kernel workgroup")
	w = min(gpc, wg ÷ wave, r.max_block ÷ wave); require(w != 0, "GPU has no resident wave")
	b = u(W(w) * wave, "GPU workgroup size overflows"); require(r.shared <= lds, "GPU tile exceeds local memory"); G(cus, b)
end
function Recipe.amd_resources(cus, wave, wg, lds, ws, r)
	b = u(W(wave) * ws, "AMD workgroup size overflows")
	require(wave != 0 && b <= wg && b <= r.max_block && ws != 0, "AMD workgroup geometry is invalid")
	require(r.shared <= lds, "AMD workgroup exceeds local memory"); G(cus, b)
end
Recipe.nvidia_resources(cus, wave, wg, bl, sl, wpc, r) = (require(r.shared <= bl, "Nvidia tile exceeds workgroup shared memory"); geometry(cus, wave, wg, sl, wpc, r))
end

# ==== BUNDLE ====
@sec BUNDLE begin
# recipe.rs 5751-6893 (mod bundle): .ogdl save/load/restore, artifact key, run_infer. Budget 32,000. Parity: bundle bytes.
# Uses QUANT decompress(::StorageFormat, bytes::Vector{UInt8}, codebook::Vector{Float64}, count) → Vector{Float64},
# GRAPH refresh_storage (encode_graph_storage). Rust FromStr/from_utf8/io::Error texts are replicated for error parity.
const H = "recipe-native-model"
# Rust io::Error Display
oe(e) = (n = e isa SystemError ? e.errnum : e isa Base.IOError ? -e.code : 0; n > 0 ? "$(Libc.strerror(n)) (os error $n)" : sprint(showerror, e))
# Rust unsigned FromStr (T = Int stands for usize), f64 FromStr; errors read "invalid <role>: <ParseError>"
function pu(s, ::Type{T}, r) where {T}
	isempty(s) && err("invalid $r: cannot parse integer from empty string")
	t = s[1] == '+' && ncodeunits(s) > 1 ? SubString(s, 2) : s
	all(c -> '0' <= c <= '9', t) || err("invalid $r: invalid digit found in string")
	v = tryparse(T, t); v === nothing ? err("invalid $r: number too large to fit in target type") : v
end
const FRX = r"^[+-]?(?:inf|infinity|nan|(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:e[+-]?[0-9]+)?)$"i
# Julia rejects literals that round to 0 or ±Inf; Rust returns them
pu(s, ::Type{Float64}, r) = isempty(s) ? err("invalid $r: cannot parse float from empty string") :
	occursin(FRX, s) ? (x = tryparse(Float64, s); x === nothing && (x = Float64(parse(BigFloat, s))); isnan(x) && s[1] == '-' ? -NaN : x) :
	err("invalid $r: invalid float literal")
va(x, T, r) = x === nothing ? err("$r is absent") : pu(x, T, r)
vs(x, T, r) = T[pu(v, T, r) for v in split(x)]
function unhex(v, r)
	require(iseven(ncodeunits(v)), "$r has an odd hexadecimal width")
	try return hex2bytes(v) catch end
	b = codeunits(v)
	map(1:2:length(b)) do i
		h = String(b[i:i+1]); occursin(r"^\+?[0-9a-fA-F]+$", h) ? parse(UInt8, lstrip(h, '+'); base=16) : err("invalid $r: invalid digit found in string")
	end
end
"Rust from_utf8 error: (valid_up_to, error_len or nothing)."
function u8e(b)
	i, n = 1, length(b)
	while i <= n
		c = b[i]; c < 0x80 && (i += 1; continue)
		w = 0xc2 <= c <= 0xdf ? 2 : 0xe0 <= c <= 0xef ? 3 : 0xf0 <= c <= 0xf4 ? 4 : 0
		w == 0 && return (i - 1, 1)
		lo, hi = c == 0xe0 ? (0xa0, 0xbf) : c == 0xed ? (0x80, 0x9f) : c == 0xf0 ? (0x90, 0xbf) : c == 0xf4 ? (0x80, 0x8f) : (0x80, 0xbf)
		for k in 1:w-1
			i + k > n && return (i - 1, nothing)
			x = b[i+k]; (k == 1 ? lo <= x <= hi : 0x80 <= x <= 0xbf) || return (i - 1, k)
		end
		i += w
	end
end
function untext(v, r)
	b = unhex(v, r); s = String(copy(b)); isvalid(s) && return s
	u, l = u8e(b)
	err("invalid $r: " * (l === nothing ? "incomplete utf-8 byte sequence from index $u" : "invalid utf-8 sequence of $l bytes from index $u"))
end
"Rust split_once(c).unwrap_or((s, \"\"))"
sp1(s, c) = (x = split(s, c; limit=2); (x[1], get(x, 2, "")))
bv(v, r) = v == "0" ? false : v == "1" ? true : err("invalid $r")
J(v, d=' ') = join((x isa AbstractFloat ? fmtd(x) : string(x) for x in v), d)

# ---- model text ----
act(v) = v <= 15 ? Activation(v) : err("invalid activation $v")
rt(r) = r.kind == :layer ? "layer,$(r.a)" : r.kind == :conv ? "conv,$(r.a),$(r.b)" : "activation,$(Int(r.act))"
function rp(v)
	f = split(v, ','); g(k) = get(f, k, nothing)
	f[1] == "layer" ? Residual(:layer, va(g(2), Int, "residual layer width"), 0, ALinear) :
	f[1] == "conv" ? Residual(:conv, va(g(2), Int, "residual filters"), va(g(3), Int, "residual kernel"), ALinear) :
	f[1] == "activation" ? Residual(:activation, 0, 0, act(va(g(2), UInt8, "residual activation"))) : err("invalid residual $(fmts(v))")
end
const OT = ((:layer, "layer", "layer width"), (:pool, "pool", "pool size"), (:attention, "attn", "attention heads"), (:rnn, "rnn", "RNN width"),
	(:gru, "gru", "GRU width"), (:lstm, "lstm", "LSTM width"), (:perceptron, "perc", "perceptron width"))
const OK, ON = Dict(v => (k, d) for (k, v, d) in OT), Dict(k => v for (k, v) in OT)
ot(o) = (k = o.kind; k == :conv ? "conv,$(o.a),$(o.b)" : k == :estimator ? "estimator,$(o.est.name),$(o.est.param)" :
	k == :residual ? "residual," * join(rt.(o.parts), ';') : k == :moe ? "moe,$(o.a)," * join(rt.(o.parts), ';') : "$(ON[k]),$(o.a)")
const EST = Dict("kmeans" => (fit_kmeans, cluster_estimator), "knn" => (fit_knn, neighbor_estimator), "svm" => (fit_svm, valid_estimator),
	"forest" => (fit_forest, positive_estimator), "bayes" => (fit_bayes, valid_estimator), "cbst" => (fit_catboost, valid_estimator),
	"xgbst" => (fit_xgboost, valid_estimator), "lgbm" => (fit_lightgbm, valid_estimator))
est(n, p) = haskey(EST, n) ? Estimator(EST[n]..., p, String(n)) : err("invalid estimator $(fmts(n))")
function opn(v)
	n, r = sp1(v, ','); f = split(r, ','); g(k) = get(f, k, nothing)
	haskey(OK, n) && return Operation(OK[n][1], va(r, Int, OK[n][2]))
	n == "conv" ? Operation(:conv, va(g(1), Int, "convolution filters"), va(g(2), Int, "convolution kernel")) :
	n == "estimator" ? (p = va(g(2), Int, "estimator parameter"); Operation(:estimator, 0, 0, est(f[1], p), Residual[])) :
	n == "residual" ? Operation(:residual, 0, 0, nothing, isempty(r) ? Residual[] : rp.(split(r, ';'))) :
	n == "moe" ? (t = sp1(r, ','); Operation(:moe, va(t[1], Int, "MoE top-k"), 0, nothing, Residual[rp(s) for s in split(t[2], ';') if !isempty(s)])) :
	err("invalid model operation $(fmts(n))")
end
bt(b) = "$(ot(b.operation))|$(Int(b.activation))|$(b.normalization === nothing ? 0 : Int(b.normalization) + 1)|$(b.quantization)|$(Int(b.profile))"
function blk(v)
	f = split(v, '|'); require(length(f) == 5, "semantic model block has the wrong width")
	z = va(f[3], UInt8, "block normalization")
	z > 2 && err("invalid block normalization")
	Block(opn(f[1]), act(va(f[2], UInt8, "block activation")), z == 0 ? nothing : BlockNormalization(z - 1),
		va(f[4], UInt16, "block quantization"), bv(f[5], "block quantization profile"))
end
mt(m) = bt.(m._blocks)
same_model(a, b) = a._loss.c == b._loss.c && a._quantization == b._quantization && mt(a) == mt(b)

# ---- semantic graphs ----
raw_weight(v) = StoredWeight(StorageFormat(0), length(v), collect(reinterpret(UInt8, v)), Float64[], copy(v))
function semantic_graph(s::StoredGraph)
	g = s.graph; ts = StoredWeight[]; ps = PredictorProgram[]
	for (i, n) in enumerate(g.nodes)
		n.parameters == 0 && continue
		n.offset + n.parameters <= length(g.parameters) || err("model parameter span is invalid")
		e = get(g.stored, i, nothing); e === nothing && (e = raw_weight(g.parameters[n.offset+1:n.offset+n.parameters]))
		require(e.count == n.parameters && length(e.arithmetic) == n.parameters, "model tensor $(i - 1) has the wrong shape")
		push!(ts, e)
	end
	for n in g.nodes
		n.op == PPredictor || continue
		o, c = n.program_offset, n.program_offset + 2n.program_count
		c <= length(g.programs) || err("fitted estimator program span is invalid")
		push!(ps, PredictorProgram(g.programs[o+1:c], rs(Int, max(n.argument[1], 0.0)), rs(Int, max(n.argument[2], 0.0)), zeros(n.parameters)))
	end
	SemanticGraph(s.model, s.precision, g.input, g.output, copy(s.inputs), copy(s.outputs), ts, ps, copy(g.frozen), deepcopy(g.state),
		copy(s.norm_mean), copy(s.norm_scale), s.target_min, s.target_span, copy(s.bn_stats), s.artifact)
end
function prec(v)
	f = split(v); require(length(f) == 5, "arithmetic format has the wrong width")
	x = ntuple(k -> pu(f[k+1], UInt8, ("arithmetic bits", "arithmetic exponent", "arithmetic mantissa", "storage mantissa")[k]), 4)
	c = saved(f[1], x); c === nothing ? err("saved arithmetic format $(f[1]) $(join(x, ' ')) is unavailable") : c
end
mutable struct SB
	m::Union{Nothing,Tuple{UInt8,UInt16}}; bl::Vector{Block}; i::Vector{String}; o::Vector{String}; is::Union{Nothing,Shape}; os::Union{Nothing,Shape}
	p::Union{Nothing,Compute}; t::Vector{StoredWeight}; pr::Vector{PredictorProgram}; fz::Vector{UInt8}; st::TrainingState
	nm::Vector{Float64}; ns::Vector{Float64}; tmin::Float64; tsp::Float64; bn::Vector{Float64}; a::String
end
SB() = SB(nothing, Block[], String[], String[], nothing, nothing, nothing, StoredWeight[], PredictorProgram[], UInt8[], TrainingState(), Float64[], Float64[], 0.0, 0.0, Float64[], "")
function finish(b::SB)
	b.is === nothing && err("semantic model has no input shape"); b.os === nothing && err("semantic model has no output shape")
	b.m === nothing && err("semantic model is absent")
	require(!isempty(b.bl), "semantic model has no blocks")
	require(b.m[1] in (0, 1, 2, 3, 4, 6), "saved model loss $(b.m[1]) is unavailable")
	m = Model(b.bl, LossFunction(b.m[1]), b.m[2])
	require(length(b.i) == elements(b.is), "semantic model input schema has the wrong width")
	require(length(b.o) == elements(b.os), "semantic model output schema has the wrong width")
	require(length(b.nm) == length(b.ns) && (isempty(b.nm) || length(b.nm) == length(b.i)), "semantic model normalization stats have the wrong width")
	require(!isempty(b.a), "native artifact identity is absent")
	require(length(b.fz) == sum((t.count for t in b.t); init=0), "semantic model frozen weights are incomplete")
	for (n, v) in (("moments", b.st.moments), ("variances", b.st.variances))
		require(isempty(v) || length(v) == length(b.fz), "semantic model $n are incomplete")
	end
	require(length(b.pr) == count(k -> k.operation.kind == :estimator, b.bl), "semantic model fitted estimator programs are incomplete")
	b.p === nothing && err("semantic model has no arithmetic format")
	SemanticGraph(m, b.p, b.is, b.os, b.i, b.o, b.t, b.pr, b.fz, b.st, b.nm, b.ns, b.tmin, b.tsp, b.bn, b.a)
end
function stored_weight(f, n, cb, x)
	b = unhex(x, "semantic tensor bytes")
	c = cb == "-" ? Float64[] : [pu(v, Float64, "semantic codebook value") for v in split(cb, ',')]
	a = f == 0 ? (require(length(b) == checked_mul(n, 8, "semantic tensor size"), "semantic raw tensor has the wrong size"); collect(reinterpret(Float64, b))) :
		decompress(StorageFormat(f), b, c, n)
	StoredWeight(StorageFormat(f), n, b, c, a)
end
# builder fields filled from a value list: kind => (field, element type, role); state fields go to b.st
const VL = Dict("frozen" => (:fz, UInt8, "frozen weight"), "moments" => (:moments, Float64, "Adam moment"), "variances" => (:variances, Float64, "Adam variance"),
	"best_loss" => (:best_loss, Float64, "best loss"), "trained_samples" => (:trained_samples, UInt64, "trained sample identity"),
	"norm_mean" => (:nm, Float64, "normalization mean"), "norm_scale" => (:ns, Float64, "normalization scale"), "bn_stats" => (:bn, Float64, "batch normalization statistics"),
	"epoch" => (:epoch, Int, "epoch"), "training_rows" => (:training_rows, Int, "training rows"), "target_min" => (:tmin, Float64, "target minimum"),
	"target_span" => (:tsp, Float64, "target span"))
ext(p) = splitext(basename(p))[2] == ".ogdl"
function Recipe.load_semantic(p)
	require(ext(p), "model path requires .ogdl")
	d = isdir(p) ? err("cannot read $p: Is a directory (os error 21)") : try read(p, String) catch e; err("cannot read $p: $(oe(e))") end
	isvalid(d) || err("cannot read $p: stream did not contain valid UTF-8")
	sc, gs, b = nothing, SemanticGraph[], nothing
	for l in eachsplit(d, '\n')
		l = strip(l); (isempty(l) || l == H) && continue
		if l == "schema"
			require(sc === nothing && b === nothing, "semantic model has more than one schema"); sc = Tuple{String,String}[]; continue
		elseif l == "graph"
			require(sc !== nothing, "semantic model has no schema"); b === nothing || push!(gs, finish(b)); b = SB(); continue
		end
		k, v = sp1(l, ' ')
		if b === nothing
			sc === nothing && err("semantic schema value precedes schema"); push!(sc, (String(k), String(v))); continue
		end
		if haskey(VL, k)
			f, T, r = VL[k]; o = hasfield(TrainingState, f) ? b.st : b
			setfield!(o, f, fieldtype(typeof(o), f) <: Vector ? vs(v, T, r) : pu(v, T, r))
		elseif k == "model"
			f = split(v); require(length(f) == 2, "semantic model header has the wrong width")
			require(b.m === nothing, "semantic graph has more than one model")
			b.m = (va(f[1], UInt8, "semantic model loss"), va(f[2], UInt16, "semantic model quantization"))
		elseif k == "block"
			b.m === nothing && err("semantic block precedes model"); push!(b.bl, blk(v))
		elseif k == "arithmetic" b.p = prec(v)
		elseif k == "in" push!(b.i, untext(v, "model input"))
		elseif k == "out" push!(b.o, untext(v, "model output"))
		elseif k == "shape"
			s = vs(v, Int, "model shape"); require(length(s) == 4, "semantic model shape has the wrong width")
			b.is, b.os = Shape(s[1], s[2]), Shape(s[3], s[4])
		elseif k == "tensor"
			f = split(v); require(length(f) == 4, "semantic tensor has the wrong width")
			push!(b.t, stored_weight(va(f[1], UInt16, "semantic tensor format"), va(f[2], Int, "semantic tensor count"), f[3], f[4]))
		elseif k == "predictor"
			f = vs(v, Float64, "fitted estimator program")
			require(length(f) >= 3 && iseven(length(f) - 3), "fitted estimator program has the wrong width")
			sl(x, r) = (j = rs(Int64, x); j >= 0 && x - trunc(x) == 0 ? j : err("invalid fitted estimator $r"))
			push!(b.pr, (l = sl(f[1], "locals"); s = sl(f[2], "stack"); PredictorProgram(f[4:end], l, s, zeros(sl(f[3], "table width")))))
		elseif k == "artifact" b.a = untext(v, "native artifact identity")
		else err("invalid semantic model value: $l")
		end
	end
	b === nothing || push!(gs, finish(b))
	require(!isempty(gs), "model has no graphs")
	sc === nothing && err("semantic model has no schema")
	(sc, gs)
end
Recipe.save_semantic(p, sc, gs) = (c = load_config(); save_semantic_graphs(p, sc, [(refresh_storage(s.graph, c); semantic_graph(s)) for s in gs]))
function Recipe.save_semantic_graphs(p, sc, gs)
	require(ext(p), "save requires an .ogdl model"); require(!isempty(gs), "model bundle has no graphs")
	d = IOBuffer(); print(d, H, "\n    schema\n")
	F(k, v) = print(d, "        ", k, ' ', v, '\n')
	for (k, v) in sc F(k, v) end
	for s in gs
		print(d, "    graph\n"); F("model", "$(s.model._loss.c) $(s.model._quantization)")
		for b in s.model._blocks F("block", bt(b)) end
		for n in s.inputs F("in", bytes2hex(codeunits(n))) end
		for n in s.outputs F("out", bytes2hex(codeunits(n))) end
		f, v = saved_fields(s.precision); F("arithmetic", "$f $(J(v))")
		F("shape", "$(s.input.channels) $(s.input.length) $(s.output.channels) $(s.output.length)")
		for t in s.tensors F("tensor", "$(t.format.code) $(t.count) $(isempty(t.codebook) ? "-" : J(t.codebook, ',')) $(bytes2hex(t.bytes))") end
		for q in s.predictors F("predictor", "$(q.locals) $(q.stack) $(length(q.table)) $(J(q.code))") end
		t = s.state
		for (k, v) in (("frozen", J(s.frozen)), ("moments", J(t.moments)), ("variances", J(t.variances)), ("best_loss", J(t.best_loss)),
			("epoch", t.epoch), ("training_rows", t.training_rows), ("trained_samples", J(t.trained_samples)), ("norm_mean", J(s.norm_mean)), ("norm_scale", J(s.norm_scale)))
			F(k, v)
		end
		s.target_span != 0 && (F("target_min", fmtd(s.target_min)); F("target_span", fmtd(s.target_span)))
		isempty(s.bn_stats) || F("bn_stats", J(s.bn_stats))
		require(!isempty(s.artifact), "native artifact identity is absent"); F("artifact", bytes2hex(codeunits(s.artifact)))
	end
	# publish atomically through an exclusively created temporary sibling
	n, Fs, h = 0, Base.Filesystem, nothing
	t = ""
	while h === nothing
		t = "$(splitext(p)[1]).ogdl.$(getpid()).$n.tmp"
		h = try Fs.open(t, Fs.JL_O_WRONLY | Fs.JL_O_CREAT | Fs.JL_O_EXCL, 0o666) catch e
			e isa Base.IOError && e.code == Base.UV_EEXIST ? (n += 1; nothing) : err("cannot write $t: $(oe(e))")
		end
	end
	try
		try write(h, take!(d)); r = ccall(:fsync, Cint, (Cint,), h.handle); r == 0 || throw(SystemError("fsync", Libc.errno())); close(h)
		catch e; close(h); err("cannot write $t: $(oe(e))") end
		try Fs.rename(t, p) catch e; err("cannot publish $p: $(oe(e))") end
	catch
		rm(t; force=true); rethrow()
	end
	nothing
end
same_structure(a, b) = a.precision == b.precision && a.input == b.input && a.output == b.output && a.inputs == b.inputs && a.outputs == b.outputs &&
	same_model(a.model, b.model) && length(a.tensors) == length(b.tensors) && all(x.format.code == y.format.code && x.count == y.count for (x, y) in zip(a.tensors, b.tensors)) &&
	length(a.frozen) == length(b.frozen)
"Rust `{:?}` of Compute."
cdbg(c) = (L(l) = "FloatLayout { sign: $(l.sign), exp: $(l.exp), man: $(l.man) }";
	c.kind == :int ? "Int(IntFormat { bits: $(c.i.bits) })" : "$(uppercasefirst(string(c.kind)))(FloatFormat { arithmetic: $(L(c.f.arithmetic)), storage: $(L(c.f.storage)) })")
function Recipe.bundle_artifact_key(m, sc, pr, g, tg)
	d = IOBuffer(); print(d, H); for (k, v) in sc print(d, k, ':', v, ';') end
	print(d, tg, "precision:", cdbg(pr), ";loss:", m._loss.c, ";quant:", m._quantization, ";blocks:", join(mt(m), '/'), ';')
	for n in g.nodes print(d, "node:", n.offset, ':', n.parameters, ':', reinterpret(UInt64, n.argument[9]), ':', elements(n.output), ';') end
	h = 0xcbf29ce484222325; for c in take!(d) h = (h ⊻ c) * 0x100000001b3 end
	"recipe-native-" * string(h; base=16, pad=16)
end
function Recipe.restore(p, sc, gs, ids)
	ispath(p) || return save_semantic(p, sc, gs)
	ss, st = load_semantic(p); cu = semantic_graph.(gs)
	if ss == sc && length(st) == length(cu) && all(same_structure(a, b) for (a, b) in zip(st, cu))
		for (c, s) in zip(gs, st)
			sb, cb = s.state.training_rows, c.graph.state.training_rows
			if sb != 0
				require(!isempty(s.state.trained_samples), "resume rejected: saved model has no training membership identity")
				require(cb <= length(ids), "current training membership is incomplete")
				t = Set(s.state.trained_samples); o = count(in(t), @view ids[cb+1:end])
				require(o == 0, "resume rejected: $o evaluation samples were previously trained, current boundary is $cb and saved boundary was $sb")
			end
			q(a, b) = length(a) == length(b) && all(map(===, a, b))
			require(q(c.norm_mean, s.norm_mean) && q(c.norm_scale, s.norm_scale) && c.target_min === s.target_min && c.target_span === s.target_span,
				"resume rejected: fitted preprocessing differs, current boundary is $cb and saved boundary was $sb")
		end
		for (c, s) in zip(gs, st)
			g = c.graph; r = g.state.training_rows; k = 0
			for (i, n) in enumerate(g.nodes)
				n.parameters == 0 && continue
				k += 1; k > length(s.tensors) && err("saved semantic tensor is absent")
				e = s.tensors[k]; require(e.count == n.parameters, "saved semantic tensor has the wrong shape")
				g.parameters[n.offset+1:n.offset+n.parameters] = e.arithmetic
				i <= length(g.stored) && (g.stored[i] = e.format.code != 0 ? e : nothing)
			end
			require(k == length(s.tensors), "saved semantic tensors are incomplete")
			g.state = s.state; g.frozen = s.frozen; g.state.training_rows = r
		end
		return
	end
	print(stderr, "mismatch: overwrite $p? Y/n "); flush(stderr)
	a = try readline(stdin; keep=true) catch e; err("cannot read answer: $(oe(e))") end
	require(!isempty(a) && strip(a) in ("", "y", "Y"), "model mismatch not overwritten")
	save_semantic(p, sc, gs)
end
"run_infer(path, input, forward(::SemanticGraph, samples) → Vector{Float64})"
function Recipe.run_infer(p, x, fw)
	_, gs = load_semantic(p); f = gs[1]
	require(length(x) == length(f.inputs), "model input expected $(length(f.inputs)) values, received $(length(x))")
	v = Dict{String,Float64}(zip(f.inputs, x)); r = Float64[]
	for s in gs
		y = Float64[haskey(v, n) ? v[n] : err("input $(fmts(n)) is absent") for n in s.inputs]
		if !isempty(s.norm_mean)
			require(length(s.norm_mean) == length(y), "model normalization expected $(length(s.norm_mean)) values, received $(length(y))")
			y = [(a - m) / c for (a, m, c) in zip(y, s.norm_mean, s.norm_scale)]
		end
		r = collect(Float64, fw(s, y))
		s.target_span > 0 && (r = [s.target_min + s.target_span * logistic(z) for z in r])
		require(length(r) == length(s.outputs), "model output expected $(length(s.outputs)) values, received $(length(r))")
		for (n, z) in zip(s.outputs, r) v[n] = z end
	end
	r
end
end

# ==== QUANT ====
@sec QUANT begin
# recipe.rs 7244-9031: fp16, k/i-quant codecs, IQ grids (encode tables compactly), StorageFormat. Budget 58,000. Parity: bytes.
end

# ==== API ====
@sec API begin
# recipe.rs 7104-7243, 9032-9277, 15440-15510 (Data builders, IntoDataSources), 18707-18717, 18853-19621 and cli.rs. Budget 36,000.
# Chaining: `x.name(args…)` on RecipeApi/Model/Data/Train/TrainingReport calls R_/M_/D_/T_/P_name(x, args…) here; `_` fields read raw.
# Other sections' fields read here: gpu.native_target (GPU selected_gpu), tape.step (GPU NativeTape). output_bias_offset is 0-based.
# Stub contracts used: selection(::StorageFormat)::Union{Nothing,UInt16}, quantization(code)::String, epoch(tape, lr, tol, cfg) → (loss, saved),
# restore(path, schema, [stored], identities) mutates stored, run_infer(path, input, (::SemanticGraph, samples) → predictions).
const Run, Loss, R2, Time, Epoch, blck, atvn, norm, tok, quant, tile = Metric.(0:10)
const all = [Run, Time, Epoch, R2, Loss, blck, atvn, norm, quant, tile]
const mse, rmse, huber, mae, bce, ce, focal = LossFunction.((0, 1, 2, 3, 4, 4, 6))
const recipe, auto, adamw, z_score, batch = RecipeApi(), Auto(), Adamw(), ZScore(), Batch()
"Names a script sees (Rust `use recipe::*`); explicit imports shadow Base's `all`."
const PRE = (:recipe, :auto, :layer, :conv, :linear, :cos, :elu, :exp, :gelu, :leak, :ln, :log, :prelu, :relu, :selu, :sigmoid, :silu,
	:tan, :tanh, :adamw, :mse, :rmse, :huber, :mae, :bce, :ce, :focal, :Run, :Loss, :R2, :Time, :Epoch, :blck, :atvn, :norm, :tok,
	:quant, :tile, :all, :z_score, :batch)
for (T, p) in ((RecipeApi, :R_), (Model, :M_), (Data, :D_), (Train, :T_), (TrainingReport, :P_))
	@eval Base.getproperty(x::$T, s::Symbol) = hasfield($T, s) ? getfield(x, s) : (a...) -> getfield(@__MODULE__, Symbol($(QuoteNode(p)), s))(x, a...)
end
"`unwrap_or_else(|e| panic!(\"{e}\"))`."
pk(f) = try f() catch e; e isa RecipeError ? panic(e.msg) : rethrow() end

# ---- Model DSL (7104-7243, 9032-9132) ----
layer(w::Integer) = Residual(:layer, w, 0, ALinear)
conv(f::Integer, k::Integer) = Residual(:conv, f, k, ALinear)
aname(a::Activation) = lowercase(string(a)[2:end])
for a in instances(Activation)
	n = Symbol(aname(a)); r = :(Residual(:activation, 0, 0, $a))
	n in (:cos, :exp, :log, :tan, :tanh) ? @eval(Base.$n() = $r) : n == :huber || @eval($n() = $r)
	a == ALinear || @eval $(Symbol(:M_, n))(m::Model) = M_activate(m, $a)
end
oname(o::Operation) = o.kind == :estimator ? o.est.name : o.kind == :attention ? "attn" : o.kind == :perceptron ? "perc" : string(o.kind)
nname(n::BlockNormalization) = n == NBatch ? "bnorm" : "lnorm"
prof(q) = selection(StorageFormat(q)) !== nothing
mpush(m::Model, o::Operation) = Model([m._blocks; Block(o, ALinear, nothing, m._quantization, prof(m._quantization))], m._loss, m._quantization)
mlast(m::Model, f, msg) = (isempty(m._blocks) && panic(msg); Model([m._blocks[1:end-1]; f(m._blocks[end])], m._loss, m._quantization))
M_activate(m::Model, a::Activation) = mlast(m, b -> (b.normalization === nothing || panic("activation must precede normalization"); with(b; activation=a)), "activation requires a preceding block")
for (n, k) in ((:layer, :layer), (:pool, :pool), (:attn, :attention), (:rnn, :rnn), (:gru, :gru), (:lstm, :lstm), (:perc, :perceptron))
	@eval $(Symbol(:M_, n))(m::Model, w::Integer) = mpush(m, Operation($(QuoteNode(k)), Int(w)))
end
M_conv(m::Model, f::Integer, k::Integer) = mpush(m, Operation(:conv, Int(f), Int(k)))
for (n, f, v) in ((:kmeans, :fit_kmeans, :cluster_estimator), (:knn, :fit_knn, :neighbor_estimator), (:svm, :fit_svm, :valid_estimator),
		(:forest, :fit_forest, :positive_estimator), (:bayes, :fit_bayes, :valid_estimator), (:cbst, :fit_catboost, :valid_estimator),
		(:xgbst, :fit_xgboost, :valid_estimator), (:lgbm, :fit_lightgbm, :valid_estimator))
	a = v == :valid_estimator ? () : (:(p::Integer),)
	@eval $(Symbol(:M_, n))(m::Model, $(a...)) = mpush(m, Operation(:estimator, 0, 0, Estimator($f, $v, $(isempty(a) ? 0 : :(Int(p))), $(string(n))), Residual[]))
end
M_res(m::Model, p) = mpush(m, Operation(:residual, 0, 0, nothing, collect(Residual, p)))
M_moe(m::Model, k::Integer, p) = mpush(m, Operation(:moe, Int(k), 0, nothing, collect(Residual, p)))
"NormalizationSelector: `batch`, or a width → Residual function (`layer`) whose Residual is a layer."
nsel(::Batch) = NBatch
nsel(f) = f(0).kind == :layer ? NLayer : panic("normalization selector must be batch or layer")
M_norm(m::Model, s) = mlast(m, b -> with(b; normalization=nsel(s)), "normalization requires a preceding block")
M_loss(m::Model, l::LossFunction) = Model(m._blocks, l, m._quantization)
function M_quantize(m::Model, f::Integer, b::Integer, v::Integer)
	q = (f % UInt16) << 12 | (v % UInt16) << 8 | UInt16(b % UInt8)
	isempty(m._blocks) ? Model(m._blocks, m._loss, q) : mlast(m, x -> with(x; quantization=q, profile=prof(q)), "")
end
"Rust Qi(.0, .1, QiSuffix{nf, k}): `q[0]`, `q[1]`, `q.nf`, `q.k`, `q.k.s` …"
struct Qk; _model::Model; s::Model; m::Model; l::Model end
struct Qi; _0::Model; _1::Model; nf::Model; k::Qk end
struct Iq; xxs::Model; xs::Model; s::Model; m::Model; nl::Model end
Base.getproperty(k::Qk, s::Symbol) = hasfield(Qk, s) ? getfield(k, s) : getproperty(getfield(k, :_model), s)
Base.getindex(q::Qi, i::Integer) = i == 0 ? q._0 : i == 1 ? q._1 : throw(BoundsError(q, i))
function M_qi(m::Model, b::Integer)
	b in (2, 3, 4, 5, 6, 8) || panic("qi bits must be 2, 3, 4, 5, 6, or 8")
	q(v) = M_quantize(m, 0, b, v); Qi(q(0), q(1), q(2), Qk(q(3), q(4), q(5), q(6)))
end
M_iq(m::Model, b::Integer) = (1 <= b <= 4 || panic("iq bits must be 1 through 4"); Iq((M_quantize(m, 1, b, v) for v in 1:5)...))
function Recipe.description(m::Model, ms)
	h(v) = any(x -> x.c == v, ms); bs = m._blocks
	o = !isempty(bs) && (b = bs[end]; b.operation.kind == :layer && b.operation.a == 1 && b.activation == ALinear && b.normalization === nothing)
	ns(b) = join([h(5) ? [oname(b.operation)] : []; h(6) && b.activation != ALinear ? [aname(b.activation)] : [];
		h(7) && b.normalization !== nothing ? [nname(b.normalization)] : []; h(9) && b.quantization != 0 ? [quantization(b.quantization)] : []], ".")
	join(filter(!isempty, map(ns, bs[1:end-o])), "/")
end

# ---- losses, Recipe (9133-9277) ----
Recipe.loss_name(l::LossFunction) = ("mse", "rmse", "huber", "mae", "bce", "", "focal")[l.c+1]
function Recipe.loss_value(l::LossFunction, p::Float64, t::Float64, th::Float64)
	d = p - t; q = clamp(logistic(p), eps(), 1.0 - eps()); c = l.c
	c <= 1 ? d * d : c == 2 ? (abs(d) <= th ? 0.5 * d * d : th * (abs(d) - 0.5 * th)) : c == 3 ? abs(d) :
	c == 4 ? -t * llog(q) - (1.0 - t) * llog(1.0 - q) : c == 6 ? (k = t >= 0.5 ? q : 1.0 - q; -powi(1.0 - k, 2) * llog(k)) : NaN
end
Recipe.data_sources(::Auto) = String[]
Recipe.data_sources(s::AbstractString) = [String(s)]
Recipe.data_sources(v) = String[String(x) for x in v]
R_data(::RecipeApi, s) = Data(data_sources(s), String[], s isa Auto, String[], String[], false, false, 1.0, nothing)
R_model(::RecipeApi) = Model(Block[], mse, 0x0000)
R_train(::RecipeApi) = Train(1, 0.001, Metric[], 1.0, nothing, nothing, nothing, FP64)
function R_infer(::RecipeApi, path, input)
	p = pk(() -> resolve_path(path)); g = pk(selected_gpu)
	pk(() -> run_infer(p, input, (s, x) -> begin
		t = native_tape(materialize_saved_graph(s, x, g, load_config()), x, Float64[], g, s.precision, s.model._loss)
		inject_bn_stats(t, s.bn_stats); forward(t); predictions(t)
	end))
end
D_target(d::Data, x) = with(d; _target=data_sources(x))
D_exclude(d::Data, x) = with(d; _exclusions=data_sources(x))
D_test(d::Data, x) = with(d; _tests=data_sources(x))
D_set(d::Data, x) = with(d; _sources=[d._sources; String(x)])
D_broadcast(d::Data) = with(d; _broadcast=true)
D_norm(d::Data, ::ZScore) = with(d; _normalize=true)
D_split(d::Data, f::Real) = with(d; _split=Float64(f))

# ---- Train builder (18853-18924) ----
T_f(t::Train, e::Integer, m::Integer) = (e != 0 && m != 0 && e + m < 64 || panic("f requires a representation no wider than 64 bits"); with(t; _precision=Compute(:f, computed(UInt8(e), UInt8(m)))))
pick(b, ks, vs, n) = (i = findfirst(==(b), ks); i === nothing ? panic("$n bits must be $(join(ks[1:end-1], ", ")), or $(ks[end])") : vs[i])
T_fp(t::Train, b::Integer) = with(t; _precision=pick(b, (8, 16, 32, 64), (FP8, FP16, FP32, FP64), "fp"))
T_int(t::Train, b::Integer) = with(t; _precision=pick(b, (1, 4, 8), (INT1, INT4, INT8), "int"))
aeq(b, w, n) = b == w || panic("assertion `left == right` failed: $n bits must be $w\n  left: $b\n right: $w")
T_bf(t::Train, b::Integer) = (aeq(b, 16, "bf"); with(t; _precision=BF16))
T_tf(t::Train, b::Integer) = (aeq(b, 32, "tf"); with(t; _precision=TF32))
T_seed(t::Train, v::Integer) = with(t; _seed=Int(v))
T_stop(t::Train, v::Real) = with(t; _stop=v == 0 ? nothing : Float64(v))
T_optimizer(t::Train, ::Adamw) = t
T_epochs(t::Train, v::Integer) = with(t; _epochs=Int(v))
T_lr(t::Train, v::Real) = with(t; _learning_rate=Float64(v))
T_log(t::Train, m) = with(t; _log_metrics=m isa Metric ? [m] : collect(Metric, m))
T_save(t::Train, p) = with(t; _save=pk(() -> resolve_path(p)))
T_resume(t::Train, p) = with(t; _resume=pk(() -> resolve_path(p)))

# ---- Train.run (18925-19243) ----
const SIG = Ref(false); const IMSG = "\ninterrupt received, finishing checkpoint\n"
intr(::Cint) = (Threads.atomic_xchg!(INTERRUPTED, true) || ccall(:write, Cssize_t, (Cint, Ptr{UInt8}, Csize_t), 2, pointer(IMSG), sizeof(IMSG)); nothing)
"Install the SIGINT handler once and unblock SIGINT on this thread (Julia's runtime blocks it for its listener)."
function sigint()
	SIG[] && return; SIG[] = true
	ccall(:signal, Ptr{Cvoid}, (Cint, Ptr{Cvoid}), SIGINT, @cfunction(intr, Cvoid, (Cint,)))
	s = zeros(UInt64, 16); s[1] = UInt64(1) << (SIGINT - 1); ccall(:pthread_sigmask, Cint, (Cint, Ptr{UInt64}, Ptr{Cvoid}), 1, s, C_NULL)
end
function T_run(t::Train, m::Model, d::Data)
	ev = d._split < 1.0 || !isempty(d._tests)
	sigint(); INTERRUPT_CHECKPOINTED[] = false
	INTERRUPTED[] && exit(INTERRUPTED_EXIT)
	r = try trun(t, m, d, ev) catch e
		INTERRUPTED[] && exit(INTERRUPTED_EXIT); e isa RecipeError ? panic(e.msg) : rethrow()
	end
	ev && pk(() -> peval(t, m, r)); r
end
ts_fit(x) = (a = foldl(fmin, x; init=Inf); b = foldl(fmax, x; init=-Inf); TargetScale(a, b == a ? 1.0 : b - a))
ts_enc(s, v) = s === nothing ? v : (v - s.minimum) / s.span
ts_dec(s, v) = s === nothing ? v : s.minimum + s.span * logistic(v)
ts_logit(v) = (v = clamp(v, eps(), 1.0 - eps()); llog(v / (1.0 - v)))
"finish_dispatch: run `f` (its RecipeError is the Rust Err), checkpoint when due, then return or rethrow."
function fin(t::Train, f, st, sc, tp, sv::Bool)
	r = try (true, f()) catch e; e isa RecipeError || rethrow(); (false, e) end
	s = INTERRUPTED[] && !Threads.atomic_xchg!(INTERRUPT_CHECKPOINTED, true) ? true : sv && !INTERRUPTED[]
	s && t._save !== nothing && checkpoint(t._save, sc, st, tp)
	r[1] ? r[2] : throw(r[2])
end
ok(f) = try f() catch e; e isa RecipeError || rethrow() end
function trun(t::Train, m::Model, d::Data, ev::Bool)
	t0 = time_ns(); p = prepare(d)
	tr = rs(UInt64, floor(Float64(p.source_rows) * d._split))
	require(tr != 0 && tr <= p.source_rows, "split must select training rows"); tr = Int(tr)
	g = selected_gpu(); c = load_config(); pr = t._precision; c = with(c; precision=pr)
	t._seed === nothing || (c = with(c; random_seed=t._seed))
	w = p.target_width; tv = tr * w; sc = m._loss.c >= 4 ? ts_fit(p.targets[1:tv]) : nothing
	tg = [ts_enc(sc, x) for x in p.targets]; th = c.activation[8]
	run = Threads.atomic_add!(RUN, UInt64(1)) + 1
	gr = compile(m, p, tg, tr, g, c, true); gr.state.training_rows = tr
	if sc !== nothing && (o = output_bias_offset(gr)) !== nothing
		for k in 0:w-1 gr.parameters[o+k+1] = ts_logit(ssum(tg[k+1:w:tv]) / tr) end
	end
	refresh_storage(gr, c)
	st = stored_graph(gr, m, d, sc, pr, native_target_label(g.native_target)); S = p.schema
	require(elements(st.graph.output) == w, "model output width must be $w")
	t._resume === nothing || restore(t._resume, S, [st], p.identities)
	ts = st.graph.state.trained_samples; append!(ts, p.identities[1:tr]); unique!(sort!(ts))
	ta = tg[1:tv]; tp = native_tape(st.graph, p.samples[1:tr*p.features], ta, g, c.precision, m._loss)
	fin(t, () -> (isempty(st.bn_stats) || inject_bn_stats(tp, st.bn_stats); forward(tp)), st, S, tp, false)
	print_devices(tp); st.bn_stats = extract_bn_stats(tp)
	ip = predictions(tp); il = model_loss(ip, ta, m._loss, th)
	tol = something(t._stop, 0.0); wr2 = any(x -> x.c == 2, t._log_metrics); es = 0.0
	require(isfinite(tol) && 0.0 <= tol <= 1.0, "stop must be between zero and one")
	for _ in 1:t._epochs
		INTERRUPTED[] && (ok(() -> fin(t, () -> err("interrupted"), st, S, tp, false)); break)
		advance(tp); ep = Int(tp.step); sh = tape_schedule(tp)
		(lo, sv, pd), s, live = live_epoch(t, m, run, ep, t._epochs, c, sh, () -> begin
			lo, sv = fin(t, () -> epoch(tp, t._learning_rate, tol, c), st, S, tp, false)
			sv && (st.bn_stats = extract_bn_stats(tp))
			fin(t, () -> nothing, st, S, tp, sv)
			pd = wr2 ? predictions(tp) : Float64[]
			fin(t, () -> nothing, st, S, tp, false); (lo, sv, pd)
		end)
		es += s; tprint(t, m, run, ep, t._epochs, lo, ta, pd, s, sv, live, sh)
		INTERRUPTED[] && exit(INTERRUPTED_EXIT)
	end
	st.bn_stats = extract_bn_stats(tp); inject_bn_stats(tp, st.bn_stats)
	fin(t, () -> forward(tp), st, S, tp, false)
	rp = predictions(tp); fl = model_loss(rp, ta, m._loss, th); pd = [ts_dec(sc, x) for x in rp]; ed = Float64[]
	gw = ev && d._autoregressive || tr < p.rows ? with_weights(st.graph, tp) : nothing
	vt(x, y) = (v = native_tape(gw, x, y, g, c.precision, m._loss); inject_bn_stats(v, st.bn_stats); forward(v); predictions(v))
	if ev && d._autoregressive
		empty!(pd); ro = Float64[]; f = p.features; sm = any(x -> x.c == 8, t._log_metrics)
		for i in 0:length(p.samples)÷f-1
			r = vt(p.samples[i*f+1:i*f+f], Float64[])
			require(length(r) == 1, "autoregressive forward must produce one char ID")
			push!(ro, r[1]); push!(pd, ts_dec(sc, r[1]))
			sm && (print(stderr, predicted_char(pd[end])); flush(stderr))
		end
		sm && println(stderr)
		fl = model_loss(ro[tr+1:end], tg[tr+1:end], m._loss, th)
	elseif tr < p.rows
		y = tg[tv+1:end]; r = vt(p.samples[tr*p.features+1:end], y)
		fl = model_loss(r, y, m._loss, th); ed = [ts_dec(sc, x) for x in r]
	end
	r2 = tr == p.rows ? coefficient(p.targets, pd) : ev && d._autoregressive ? coefficient(p.targets[tr+1:end], pd[tr+1:end]) :
		coefficient(p.targets[tv+1:end], ed)
	isempty(ed) || (pd = ed)
	fin(t, () -> nothing, st, S, tp, true)
	TrainingReport(il, fl, ip, pd, r2, tape_tile(tp), tape_schedule(tp), run, Int(tp.step), (time_ns() - t0) / 1e9, es)
end
with_weights(g::Graph, tp) = (g = deepcopy(g); g.parameters = weights(tp); g)

# ---- progress lines (19244-19510) ----
function tprint(t::Train, m::Model, run, ep, n, lo, ta, pd, s, ck, live, sh)
	isempty(t._log_metrics) && return
	r2 = any(x -> x.c == 2, t._log_metrics) ? coefficient(ta, pd) : nothing
	wprog(mline(loss_name(m._loss), description(m, t._log_metrics), t._log_metrics, n, sh, Metrics(run, ep, lo, r2, s, ck, false)), live, true)
end
function peval(t::Train, m::Model, r::TrainingReport)
	ms = isempty(t._log_metrics) ? [Loss, R2] : t._log_metrics
	wprog(mline(loss_name(m._loss), description(m, ms), ms, t._epochs, r._schedule, Metrics(r._run, r._epoch, r._final_loss, r._r2, r._seconds, false, true)), false, true)
end
col(n, c, v) = "$n \e[38;2;$(c)m$v\e[0m"
function mline(loss, topo, ms, n, sh, x::Metrics)
	v = String[]; tp = false
	for m in ms
		c = m.c
		push!(v, c == 0 ? col(x.evaluation ? "eval" : "run", "242;40;60", x.run) :
			c == 1 ? col(loss, "0;174;107", x.loss === nothing ? "   ..." : fmtp(x.loss, 4)) :
			c == 2 ? col("r2", "39;125;255", lpad(x.r2 === nothing ? "..." : fmtp(x.r2, 4), 7)) :
			c == 3 ? col("time", "255;194;0", x.seconds < 1.0 ? lpad(fmtp(x.seconds * 1000.0, 3), 7) * " ms" : lpad(fmtp(x.seconds, 4), 8) * " s") :
			c == 4 ? col("epoch", "135;90;251", lpad(x.epoch, ndigits(max(n, 1)))) :
			c in (5, 6, 7, 9) ? (tp || isempty(topo) ? continue : (tp = true; topo)) :
			c == 8 || isempty(sh) ? continue : c == 10 ? col("tile", "135;90;251", sh) : panic("internal error: entered unreachable code"))
	end
	x.checkpoint && push!(v, "\e[1;32m← checkpoint\e[0m")
	join(v, "  ")
end
function wprog(l, r::Bool, c::Bool, io::IO=stderr)
	isempty(l) && !r && return
	f = (isempty(l) ? "\r\e[2K\e[?7h" : r ? "\r\e[2K" * (c ? "\e[?7h" : "") : c ? "" : "\e[?7l\r\e[2K") * l * (c ? "\n" : "")
	try write(io, f); flush(io) catch e; err("cannot write epoch progress: $(sprint(showerror, e))") end
	nothing
end
function live_epoch(t::Train, m::Model, run, ep, n, c::Config, sh, f)
	t0 = time_ns(); el() = (time_ns() - t0) / 1e9; ms = t._log_metrics
	ln, ds = loss_name(m._loss), description(m, ms)
	L(s) = mline(ln, ds, ms, n, sh, Metrics(run, ep, nothing, nothing, s, false, false))
	l = L(0.0)
	(isempty(l) || !(stderr isa Base.TTY)) && return (f(), el(), false)
	wprog(l, false, false); dn = Threads.Atomic{Bool}(false); dt = 1 / c.progress_refresh_hz
	u = Threads.@spawn begin
		row = false
		while true
			if timedwait(() -> dn[], dt; pollint=min(dt, 0.001)) == :ok
				INTERRUPTED[] && !row && wprog(L(el()), false, false)
				return row || INTERRUPTED[]
			end
			i = INTERRUPTED[]; wprog(L(el()), row || !i, false); row |= i
		end
	end
	r = try (true, f()) catch e; (false, e) end
	dn[] = true
	try fetch(u) catch e; e isa TaskFailedException && e.task.result isa RecipeError ? throw(e.task.result) : err("epoch progress panicked") end
	r[1] || (try wprog("", true, false) catch end; throw(r[2]))
	(r[2], el(), true)
end
for n in (:initial_loss, :final_loss, :initial_predictions, :predictions, :r2, :epoch_seconds)
	@eval $(Symbol(:P_, n))(r::TrainingReport) = getfield(r, $(QuoteNode(Symbol(:_, n))))
end
P_tile(r::TrainingReport) = UInt32[r._tile.m, r._tile.n, r._tile.k]
function Recipe.model_loss(p, t, l::LossFunction, th)
	r = ssum(((a, b),) -> loss_value(l, a, b, th), zip(p, t)) / length(t)
	l.c == 1 ? sqrt(r) : r
end
Recipe.predicted_char(p::Float64) = (require(isfinite(p), "autoregressive forward produced a nonfinite char ID"); CHAR_IDS[rs(Int, clamp(rround(p), 0.0, 99.0))+1])
function Recipe.coefficient(t, p)
	u = ssum(t) / length(t); r = ssum(((a, b),) -> powi(a - b, 2), zip(t, p)); s = ssum(x -> powi(x - u, 2), t)
	s == 0.0 ? 0.0 : 1.0 - r / s
end

# ---- CLI (cli.rs): recipe [--device <name>] <source.jl> [export] ----
const USAGE = "usage: recipe [--device <name>] <source.jl> [export]"
bad(m) = (println(stderr, m); 2)
"A Rust panic's report and status (101)."
pan(m) = (print(stderr, "\nthread 'main' panicked:\n", m, "\n"); 101)
function cli(a)
	s = o = d = nothing; i = 1
	while i <= length(a)
		x = a[i]; i += 1
		if x == "--device"
			i > length(a) && return bad(USAGE); d === nothing || return bad("duplicate --device"); d = a[i]; i += 1
		elseif startswith(x, "--") return bad(USAGE)
		elseif s === nothing s = x
		elseif o === nothing o = x
		else return bad(USAGE) end
	end
	s === nothing && return bad(USAGE)
	splitext(s)[2] == ".jl" || return bad("recipe requires a Julia source")
	o === nothing ? script(s, d) : o == "export" ? export_(s, d) : bad(USAGE)
end
function export_(s, d)
	ispath(s) || return pan("cannot inspect $s: No such file or directory (os error 2)")
	n = d === nothing ? "" : last(split(d, ':'))
	d === nothing || n == "cpu" || startswith(n, "amd") || startswith(n, "nv") || return bad("export device must be cpu, an amd device, or an nv device")
	art = Pair{String,String}[]
	if d === nothing || startswith(n, "amd")
		for (key, suf) in (("RECIPE_HSA_CODE_OBJECTS", "hsaco"), ("RECIPE_HSA_ASSEMBLIES", "amd.s"))
			for pair in split(get(ENV, key, ""), ';'; keepempty=false)
				occursin('=', pair) || continue
				target, path = split(pair, '='; limit=2)
				occursin(r"^[A-Za-z0-9_.+-]+$", target) || return bad("invalid export target")
				push!(art, "$target.$suf" => path)
			end
		end
	end
	ptx = get(ENV, "RECIPE_NV_PTX", "")
	(d === nothing || startswith(n, "nv")) && !isempty(ptx) && push!(art, "ptx" => ptx)
	isempty(art) && return pan("Recipe artifacts for $(something(d, "this build")) were not compiled")
	for (ext, compiled) in art
		out = joinpath(dirname(s), "recipe.$ext")
		try
			isfile(compiled) || return pan("cannot export $out: missing $compiled")
			samefile(compiled, out) || open(dst -> open(src -> write(dst, src), compiled), out, "w")
		catch e
			return pan("cannot export $out: $(sprint(showerror,e))")
		end
		println(stderr, "exported: ", out)
	end
	0
end
"Run a script in a fresh module that sees the Rust prelude (PRE) and Recipe; the script's exit() ends the process."
function script(s, d)
	d === nothing || (ENV["RECIPE_DEVICE"] = d)
	m = Module(:Script); Core.eval(m, Expr(:using, Expr(:(:), Expr(:., fullname(@__MODULE__)...), Expr.(:., PRE)...)))
	Core.eval(m, :(const Recipe = $Recipe))
	try Base.include(m, s); 0 catch e
		e = e isa LoadError ? e.error : e
		e isa Union{Meta.ParseError,SystemError,UndefVarError,MethodError} ? (showerror(stderr, e); println(stderr); 1) :
			pan(e isa Union{Panic,RecipeError} ? e.msg : sprint(showerror, e))
	end
end
Recipe.julia_main()::Cint = cli(ARGS)
end

# ==== GRAPH ====
@sec GRAPH begin
# recipe.rs 9409-10397, 10588-10642: graph storage, compile, lowering, stored_graph. Budget 28,000. Parity: graph dumps.
# Uses QUANT valid spec unavailable encode selection tensor, GPU narrow, ML surrogate_model graph_inputs fit_surrogate
# predict_rows (Predictor.program), BUNDLE bundle_artifact_key. Offsets stay 0-based as in Rust; slices add 1.
"Operation::name."
oname(o::Operation) = o.kind == :estimator ? o.est.name : o.kind == :attention ? "attn" : o.kind == :perceptron ? "perc" : string(o.kind)
rg(n::Node) = n.offset+1:n.offset+n.parameters
function Recipe.encode_graph_storage(g::Graph, c::Config)
	require(length(g.stored) == length(g.nodes), "model graph storage spans are incomplete")
	for (i, n) in enumerate(g.nodes)
		(n.parameters == 0 || n.argument[9] == 0) && (g.stored[i] = nothing; continue)
		f = StorageFormat(rs(UInt16, n.argument[9])); spec(f) === nothing && throw(unavailable(f))
		r, v = rg(n), g.state.variances
		g.stored[i] = encode(f, g.parameters[r], length(v) >= last(r) && any(>(0), v[r]) ? v[r] : ones(n.parameters), c)
	end
end
function Recipe.compile(m::Model, d::Prepared, t, rows, gpu, c::Config, init::Bool)
	B = m._blocks; nb = length(B); require(nb > 0, "model must contain a block")
	for b in B; f = StorageFormat(b.quantization); f.code != 0 && !valid(f) && throw(unavailable(f)) end
	g = Graph(B[1].operation.kind in (:conv, :pool) ? something(d.sequence, Shape(1, d.features)) : Shape(d.features, 1))
	for (i, b) in enumerate(B)
		g.block_index = i - 1; g.block_kind = oname(b.operation); lower_block(g, b, nb, d, t, rows, gpu, c)
	end
	q = m._quantization; pf = B[end].profile ? StorageFormat(B[end].quantization) : nothing
	if g.output.channels != d.target_width || g.output.length != 1
		lconv(g, d.target_width, g.output.length); q != 0 && (g.nodes[end].argument[9] = q)
		pf = selection(StorageFormat(q)) === nothing ? nothing : StorageFormat(q)
	end
	if pf !== nothing
		i = findlast(n -> n.parameters != 0 && n.block_index + 1 == nb, g.nodes)
		i === nothing || (g.nodes[i].argument[9] = tensor(pf, 0x00, false, true))
	end
	if init
		initialize_graph(g, c); o = output_bias_offset(g)
		o === nothing || (g.parameters[o+1] = ssum(d.targets[1:rows]) / rows)
	end
	encode_graph_storage(g, c); g
end
function Recipe.materialize_saved_graph(s::SemanticGraph, x, gpu, c::Config)
	o, ip = s.output, s.input; T = s.tensors
	p = Prepared(collect(Float64, x), zeros(elements(o)), max(elements(o), 1), 1, 1, elements(ip), DataSchema(), ip.length > 1 ? ip : nothing,
		false, copy(s.norm_mean), copy(s.norm_scale), UInt64[], copy(s.predictors))
	g = compile(s.model, p, p.targets, 1, gpu, c, false)
	require(g.input == ip, "saved semantic input shape does not match the compiled model")
	require(g.output == o, "saved semantic output shape does not match the compiled model")
	require(length(g.parameters) == sum(e -> e.count, T; init=0), "saved semantic weights do not match the compiled model")
	k = 0
	for (i, n) in enumerate(g.nodes)
		n.parameters == 0 && continue
		k < length(T) || err("saved semantic tensor is absent"); e = T[k+=1]
		require(e.count == n.parameters, "saved semantic tensor has the wrong shape")
		g.parameters[rg(n)] = e.arithmetic; i <= length(g.stored) && (g.stored[i] = e.format.code != 0 ? deepcopy(e) : nothing)
	end
	require(k == length(T), "saved semantic tensors are incomplete")
	g.frozen = copy(s.frozen); g.state = deepcopy(s.state); g
end
function Recipe.append_graph(g::Graph, p::Graph)
	s, nb, wb, pb = g.source, narrow(length(g.nodes), "model graph nodes"), length(g.parameters), length(g.programs)
	for n in p.nodes
		n.source = n.source < 0 ? s : n.source + nb; n.second >= 0 && (n.second += nb)
		n.offset = checked_add(n.offset, wb, "model weight offset")
		n.program_count != 0 && (n.program_offset = checked_add(n.program_offset, pb, "model program offset"))
	end
	for f in (:parameters, :frozen, :programs, :stored, :nodes); append!(getfield(g, f), getfield(p, f)) end
	g.output = p.output; g.source = narrow(length(g.nodes), "model graph nodes") - 1
end
function Recipe.lower_block(g::Graph, b::Block, total, d, t, rows, gpu, c::Config)
	sk, f1, o = g.source, length(g.nodes), b.operation; k = o.kind
	k in (:layer, :perceptron) ? lproj(g, o.a) : k == :conv ? lconv(g, o.a, o.b) : k == :pool ? lpool(g, o.a) :
	k == :attention ? lattn(g, o.a) : k == :rnn ? lscan(g, o.a, 1) : k == :gru ? lscan(g, o.a, 3) : k == :lstm ? lscan(g, o.a, 4) :
	k == :residual ? lres(g, o.parts, sk, c) : k == :moe ? lmoe(g, o.a, o.parts, c) : (initialize_graph(g, c); lest(g, o.est, d, t, rows, gpu, c))
	b.activation != ALinear && lact(g, b.activation, c)
	b.normalization === nothing || pnode(g, PNormalize, g.output, 0, arguments(Int(b.normalization), number("normalization epsilon", MT["normalization-epsilon"])), -2)
	if b.quantization != 0
		i, e = g.block_index, total ÷ 8; more = i < e || i >= 7total ÷ 8 || (i - e) % 3 == 2; r = 0
		for n in g.nodes[f1+1:end]
			n.parameters == 0 && continue
			n.argument[9] = b.profile ? tensor(StorageFormat(b.quantization), oname(o) == "attn" ? r % UInt8 : 0x00, more, false) : b.quantization; r += 1
		end
	end
	narrow(checked_mul(rows, elements(g.output), "node batch"), "GPU node batch"); nothing
end
function pnode(g, o, out, np, a, sec)
	s, off = g.source, length(g.parameters); append!(g.parameters, zeros(checked_add(off, np, "model parameters") - off))
	append!(g.frozen, zeros(UInt8, length(g.parameters) - length(g.frozen)))
	push!(g.nodes, Node(o, s, sec, g.output, out, off, np, a, 0, 0, g.block_index, g.block_kind)); push!(g.stored, nothing)
	g.output = out; g.source = length(g.nodes) - 1
end
function pprog(g, sec, v, p)
	po = length(g.programs); append!(g.programs, p.v); pnode(g, PElementwise, g.output, length(v), arguments(0, 0), sec)
	n = g.nodes[end]; g.parameters[n.offset.+(1:length(v))] = v; n.program_offset = po; n.program_count = length(p.v) ÷ 3
end
function ppred(g, p::PredictorProgram)
	po = length(g.programs); append!(g.programs, p.code); pnode(g, PPredictor, Shape(1, 1), length(p.table), arguments(p.locals, p.stack), -2)
	n = g.nodes[end]; n.program_offset = po; n.program_count = length(p.code) ÷ 2; g.parameters[rg(n)] = p.table; g.frozen[rg(n)] .= 1
end
function lact(g, a, c)
	if a == ARelu && !isempty(g.nodes)
		n = g.nodes[end]
		g.source == length(g.nodes) - 1 && n.op == PContraction && n.argument[2] == 0 && (n.argument[2] = 1.0; return)
	end
	a == ALinear && panic("internal error: entered unreachable code")
	p, x, A = ScalarProgram(), -1.0, c.activation
	K(v) = constant(p, v); B(o, l, r) = op(p, o, l, r); U(o, v) = unary(p, o, v); M(l, r) = B(SMultiply, l, r)
	z, o = K(0.0), K(1.0); ps = B(SGreater, x, z)
	if a == ACos; U(SCos, x)
	elseif a == AExp || a == ATanh; U(a == AExp ? SExp : STanh, x)
	elseif a in (ALog, ALn)
		m = U(SLog, B(SAdd, o, U(SAbsolute, x))); s = choose(p, ps, m, B(SSubtract, z, m))
		a == ALog && B(SDivide, s, K(2.302585092994046))
	elseif a == AHuber
		h = K(A[8]); b = U(SAbsolute, x); l = B(SGreater, b, h); q = M(x, x); f = K(0.5); s = M(f, q)
		choose(p, l, M(h, B(SSubtract, b, M(f, h))), s)
	elseif a == ATan; s = U(SSin, x); B(SDivide, s, U(SCos, x))
	elseif a == ARelu; select(p, ps, x)
	elseif a in (ALeak, AElu, ASelu, APrelu)
		n = a == ALeak ? M(K(A[1]), x) : a == APrelu ? M(B(SParameter, 0.0, 0.0), x) :
			(s = B(SSubtract, U(SExp, select(p, B(SSubtract, o, ps), x)), o); M(K(A[(a == ASelu) + 3]), s))
		s = choose(p, ps, x, n); a == ASelu && M(K(A[5]), s)
	elseif a in (ASigmoid, ASilu)
		f = K(0.5); s = M(f, B(SAdd, U(STanh, M(f, x)), o)); a == ASilu && M(x, s)
	else
		u = M(M(x, x), x); u = M(K(A[7]), u); u = B(SAdd, x, u); u = M(K(A[6]), u); u = B(SAdd, o, U(STanh, u)); M(M(K(0.5), x), u)
	end
	pprog(g, -2, a == APrelu ? [A[2]] : Float64[], p)
end
lproj(g, ch) = (require(ch != 0, "layer width must be positive");
	pnode(g, PContraction, Shape(ch, g.output.length), checked_add(checked_mul(g.output.channels, ch, "projection matrix"), ch, "projection bias"), zeros(9), -2))
function lconv(g, f, k)
	require(f != 0 && k != 0, "convolution dimensions must be positive"); require(k <= g.output.length, "convolution kernel exceeds sequence length")
	np = checked_add(checked_mul(f, checked_mul(g.output.channels, k, "convolution window"), "conv matrix"), f, "conv bias")
	pnode(g, PContraction, Shape(f, g.output.length - k + 1), np, arguments(k, 0), -2)
end
Recipe.output_bias_offset(g::Graph) = (i = findlast(n -> n.op == PContraction, g.nodes); i === nothing ? nothing : (n = g.nodes[i]; n.offset + n.parameters - n.output.channels))
lpool(g, s) = (require(s != 0, "pool window must be positive"); pnode(g, PPool, Shape(g.output.channels, cld(g.output.length, s)), 0, arguments(s, 0), -2))
function lattn(g, h)
	ip = g.output; require(h != 0 && ip.channels % h == 0, "attention head partition is invalid")
	lproj(g, checked_mul(ip.channels, 3, "attention QKV projection width")); w = ip.channels ÷ h
	pnode(g, PAttention, ip, 0, Float64[h, h, w, 0, 0, sqrt(w), 0, 0, 0], -2); lproj(g, ip.channels)
end
rst(g, s, sh) = (g.source = s; g.output = sh)
gp(g, a, b, sh, f, v=Float64[]) = (p = ScalarProgram(); f(p); rst(g, a, sh); pprog(g, b, v, p); g.source)
bin(g, a, b, sh, o) = gp(g, a, b, sh, p -> op(p, o, -1.0, -2.0))
gact(g, s, sh, v, c) = (rst(g, s, sh); v != ALinear && lact(g, v, c); g.source)
"Residual part: layer, conv, or activation (linear skipped unless `lin`, where Rust reaches unreachable!)."
part(g, v::Residual, c, lin=false) = v.kind == :layer ? lproj(g, v.a) : v.kind == :conv ? lconv(g, v.a, v.b) : (lin || v.act != ALinear) && lact(g, v.act, c)
function rmask(g, S, j, sh, k)
	r = gp(g, S[j], -2, sh, p -> constant(p, 0.0))
	for i in eachindex(S)
		i == j && continue; h = bin(g, S[i], S[j], sh, SGreater)
		i < j && (l = bin(g, S[j], S[i], sh, SGreater); u = bin(g, h, l, sh, SAdd); h = bin(g, h, gp(g, u, -2, sh, p -> op(p, SSubtract, constant(p, 1.0), -1.0)), sh, SAdd))
		r = bin(g, r, h, sh, SAdd)
	end
	gp(g, r, -2, sh, p -> op(p, SGreater, constant(p, Float64(k)), -1.0))
end
function lmoe(g, k, E, c)
	require(!isempty(E), "moe requires an expert"); require(k != 0 && k <= length(E), "moe top-k is invalid")
	s, ip, br, out = g.source, g.output, Int32[], nothing
	for v in E
		rst(g, s, ip); part(g, v, c); out === nothing || require(g.output == out, "moe experts must have one output shape")
		out = g.output; push!(br, g.source)
	end
	S = map(E) do _
		rst(g, s, ip); lproj(g, out.channels); require(g.output == out, "moe router shape does not match its experts"); g.source
	end
	m = foldl((a, b) -> gp(g, a, b, out, p -> choose(p, op(p, SGreater, -1.0, -2.0), -1.0, -2.0)), S)
	W = map(eachindex(S)) do j
		x = gact(g, bin(g, S[j], m, out, SSubtract), out, AExp, c); bin(g, rmask(g, S, j, out, k), x, out, SMultiply)
	end
	dn = foldl((a, b) -> bin(g, a, b, out, SAdd), W); r = nothing
	for (j, b) in enumerate(br)
		u = bin(g, bin(g, W[j], dn, out, SDivide), b, out, SMultiply); r = r === nothing ? u : bin(g, r, u, out, SAdd)
	end
	rst(g, r, out)
end
function lscan(g, ch, n)
	require(ch != 0, "recurrent width must be positive")
	i, s = checked_mul(g.output.channels, ch, "scan input matrix"), checked_mul(ch, ch, "scan state matrix")
	st = checked_add(checked_add(i, s, "scan gate"), ch, "scan bias")
	pnode(g, PScan, Shape(ch, g.output.length), checked_mul(n, st, "scan parameters"), arguments(n, 0), -2)
end
function lres(g, P, sk, c)
	sh = g.output; require(!isempty(P), "residual branch must contain an operation")
	for v in P; part(g, v, c, true) end
	require(g.output == sh, "residual shape mismatch"); pprog(g, sk, Float64[], (p = ScalarProgram(); op(p, SAdd, -1.0, -2.0); p))
end
function lest(g, e::Estimator, d, t, rows, gpu, c)
	s, ip = g.source, g.output; n = elements(ip); np = count(x -> x.op == PPredictor, g.nodes)
	P(x, y, r, tc) = Prepared(x, y, 1, r, r, n, DataSchema(), nothing, tc, Float64[], Float64[], UInt64[], PredictorProgram[])
	if np < length(d.fitted)
		pg = d.fitted[np+1]; b = P(zeros(n), [0.0], 1, false)
		sg = compile(surrogate_model(c.surrogate_width), b, b.targets, 1, gpu, c, false); fill!(sg.frozen, 1)
	else
		e.validate(e.param, rows); x = graph_inputs(g, d.samples, d.targets, rows, gpu, c.precision)
		q = P(copy(x), t[1:rows], rows, d.target_categorical); y = predict_rows(e.fit(e.param, q, rows, c, true), x, n)
		pg = e.fit(e.param, q, rows, c, false).program; sg = fit_surrogate(ip, x, y, c.surrogate_width, gpu, c)
	end
	rst(g, s, ip); ppred(g, pg); r = g.source; rst(g, s, ip)
	gp(g, r, append_graph(g, sg), Shape(1, 1), p -> op(p, SStraightThrough, -1.0, -2.0)); nothing
end
function Recipe.initialize_graph(g::Graph, c::Config)
	s, P = c.random_seed % UInt64, g.parameters
	for n in g.nodes
		n.op == PElementwise && continue
		f = c.initial / sqrt(Float64(max(n.parameters ÷ max(n.output.channels, 1), 1)))
		for i in rg(n)
			g.frozen[i] == 0 || continue
			s = s * 0x5851f42d4c957f2d + 0x14057b7ef767814f; P[i] = (Float64(s >> 11) / 9007199254740992.0 * 2 - 1) * f
		end
		o, e, ch = n.offset, n.offset + n.parameters, n.output.channels
		n.op == PContraction && (P[e-ch+1:e] .= 0)
		if n.op == PScan
			im, sm = n.input.channels * ch, ch * ch; sd, G = im + sm + ch, rs(Int, n.argument[1])
			for k in 0:G-1; P[o+k*sd+im+sm+1:o+(k+1)sd] .= 0 end
			G == 4 && (P[o+sd+im+sm+1:o+2sd] .= 1)
		end
	end
end
function Recipe.stored_graph(g::Graph, m::Model, d::Data, sc, pr::Compute, tg)
	a, p = d._autoregressive, d._prepared; ok = p isa Prepared
	ins = a ? ["char$(i-1).u$(uppercase(string(UInt32(h); base=16, pad=4))).$j" for (i, h) in enumerate(CHAR_IDS) for j in 0:g.input.length-1] :
		["input$i" for i in 0:elements(g.input)-1]
	StoredGraph(deepcopy(g), deepcopy(m), pr, ins, a ? ["char-id"] : isempty(d._target) ? ["target"] : copy(d._target),
		ok ? copy(p.norm_mean) : Float64[], ok ? copy(p.norm_scale) : Float64[], sc === nothing ? 0.0 : sc.minimum, sc === nothing ? 0.0 : sc.span,
		Float64[], bundle_artifact_key(m, ok ? copy(p.schema) : DataSchema(), pr, g, tg))
end
end

# ==== GPU ====
@sec GPU begin
# recipe.rs 10643-13468: NativeTape, Buffer, Kernel, Cuda, Hsa, Gpu, NativeProgram, devices (no CPU device). Budget 72,000. Needs GPU.
# Spike bindings (recipe-julia-spike, U0): dlopen/dlsym + ccall. Adapt to recipe.rs's Library/Cuda/Hsa structs.
const CU_SYMBOLS = (:cuInit, :cuDriverGetVersion, :cuDeviceGetCount, :cuDeviceGet, :cuDeviceGetName, :cuDeviceGetAttribute,
	:cuDeviceTotalMem_v2, :cuCtxCreate_v2, :cuCtxDestroy_v2, :cuCtxSetCurrent, :cuCtxSynchronize, :cuModuleLoadData,
	:cuModuleUnload, :cuModuleGetFunction, :cuMemAlloc_v2, :cuMemFree_v2, :cuMemcpyHtoD_v2, :cuMemcpyDtoH_v2, :cuLaunchKernel, :cuGetErrorName)
struct Drv; library::Ptr{Cvoid}; f::Dict{Symbol,Ptr{Cvoid}} end
drv_open(lib, syms) = (l = Libdl.dlopen(lib; throw_error=false); l === nothing ? nothing : Drv(l, Dict(s => Libdl.dlsym(l, s) for s in syms)))
cu_open() = drv_open(MR["nvidia-runtime"], CU_SYMBOLS)
function cu_error(d::Drv, s::Cint)
	n = Ref{Ptr{UInt8}}(C_NULL)
	ccall(d.f[:cuGetErrorName], Cint, (Cint, Ref{Ptr{UInt8}}), s, n) == 0 && n[] != C_NULL ? unsafe_string(n[]) : "CUDA error $s"
end
cu_check(d::Drv, s::Cint, a) = s == 0 || err("NVIDIA $a: $(cu_error(d, s))")
struct CuDevice; index::Int; handle::Cint; name::String; target::String; sms::Int; memory::UInt64 end
function cu_devices(d::Drv)
	cu_check(d, ccall(d.f[:cuInit], Cint, (Cuint,), 0), "initialization")
	c = Ref{Cint}(0); cu_check(d, ccall(d.f[:cuDeviceGetCount], Cint, (Ref{Cint},), c), "device enumeration")
	map(0:c[]-1) do i
		h = Ref{Cint}(0); cu_check(d, ccall(d.f[:cuDeviceGet], Cint, (Ref{Cint}, Cint), h, i), "device query")
		nm = zeros(UInt8, 256); cu_check(d, ccall(d.f[:cuDeviceGetName], Cint, (Ptr{UInt8}, Cint, Cint), nm, 256, h[]), "name query")
		at(k) = (o = Ref{Cint}(0); cu_check(d, ccall(d.f[:cuDeviceGetAttribute], Cint, (Ref{Cint}, Cint, Cint), o, k, h[]), "attribute $k"); o[])
		m = Ref{Csize_t}(0); cu_check(d, ccall(d.f[:cuDeviceTotalMem_v2], Cint, (Ref{Csize_t}, Cint), m, h[]), "VRAM size")
		CuDevice(i, h[], unsafe_string(pointer(nm)), "sm_$(at(Cint(75)))$(at(Cint(76)))", at(Cint(16)), m[])  # compute major/minor, SM count
	end
end
const HS_SYMBOLS = (:hsa_init, :hsa_shut_down, :hsa_status_string, :hsa_iterate_agents, :hsa_agent_get_info,
	:hsa_amd_agent_iterate_memory_pools, :hsa_amd_memory_pool_get_info, :hsa_amd_memory_pool_allocate, :hsa_amd_memory_pool_free,
	:hsa_amd_agents_allow_access, :hsa_memory_copy, :hsa_queue_create, :hsa_queue_destroy, :hsa_queue_add_write_index_scacq_screl,
	:hsa_signal_create, :hsa_signal_destroy, :hsa_signal_store_screlease, :hsa_signal_wait_scacquire,
	:hsa_code_object_reader_create_from_memory, :hsa_code_object_reader_destroy, :hsa_executable_create_alt,
	:hsa_executable_load_agent_code_object, :hsa_executable_freeze, :hsa_executable_get_symbol_by_name,
	:hsa_executable_symbol_get_info, :hsa_executable_destroy)
# hsa.h values: agent info NAME 0, WAVEFRONT_SIZE 6, DEVICE 17, AMD CU count 0xA002, product 0xA009; pool SEGMENT 0, GLOBAL_FLAGS 1,
# flags KERNARG_INIT 1, COARSE_GRAINED 4; symbol KERNEL_OBJECT 22, KERNARG_SIZE 11, GROUP_SIZE 13, PRIVATE_SIZE 14;
# packet KERNEL_DISPATCH 2, FENCE_SYSTEM 2, SIGNAL_LT 2, WAIT_BLOCKED 0. hsa_queue_t: base_address @8, doorbell @16, size @24.
hs_open() = drv_open(MR["hsa-runtime"], HS_SYMBOLS)
function hs_check(d::Drv, s::Cint, a)
	s == 0 && return
	t = Ref{Ptr{UInt8}}(C_NULL); ccall(d.f[:hsa_status_string], Cint, (Cint, Ref{Ptr{UInt8}}), s, t)
	err("AMD $a: " * (t[] == C_NULL ? "HSA status $s" : unsafe_string(t[])))
end
mutable struct Collected; items::Vector{UInt64} end
hs_collect(h::UInt64, p::Ptr{Cvoid})::Cint = (push!((unsafe_pointer_to_objref(p)::Collected).items, h); Cint(0))
hs_iterate(f) = (c = Collected(UInt64[]); GC.@preserve c f(@cfunction(hs_collect, Cint, (UInt64, Ptr{Cvoid})), pointer_from_objref(c)); c.items)
hs_agents(d) = hs_iterate((cb, p) -> hs_check(d, ccall(d.f[:hsa_iterate_agents], Cint, (Ptr{Cvoid}, Ptr{Cvoid}), cb, p), "agent iteration"))
hs_pools(d, a::UInt64) = hs_iterate((cb, p) -> hs_check(d, ccall(d.f[:hsa_amd_agent_iterate_memory_pools], Cint, (UInt64, Ptr{Cvoid}, Ptr{Cvoid}), a, cb, p), "pool iteration"))
hs_info(d, a::UInt64, k, ::Type{T}) where {T} = (o = Ref{T}(); hs_check(d, ccall(d.f[:hsa_agent_get_info], Cint, (UInt64, Cint, Ptr{Cvoid}), a, k, o), "agent info $k"); o[])
hs_info_string(d, a::UInt64, k) = (b = zeros(UInt8, 64); hs_check(d, ccall(d.f[:hsa_agent_get_info], Cint, (UInt64, Cint, Ptr{UInt8}), a, k, b), "agent info $k"); unsafe_string(pointer(b)))
function hs_pool(d, agent::UInt64, mask::UInt32)
	for p in hs_pools(d, agent)
		s, f = Ref{UInt32}(99), Ref{UInt32}(0)
		hs_check(d, ccall(d.f[:hsa_amd_memory_pool_get_info], Cint, (UInt64, Cint, Ptr{Cvoid}), p, 0, s), "pool segment")
		s[] == 0 || continue
		hs_check(d, ccall(d.f[:hsa_amd_memory_pool_get_info], Cint, (UInt64, Cint, Ptr{Cvoid}), p, 1, f), "pool flags")
		f[] & mask != 0 && return p
	end
	err("AMD pool with flags $mask is absent")
end
struct HsDevice; index::Int; agent::UInt64; target::String; name::String; cus::Int; wave::Int end
"GPU agents (device type 1), discrete or not."
hs_devices(d) = (r = HsDevice[]; for a in hs_agents(d)
	hs_info(d, a, 17, UInt32) == 1 && push!(r, HsDevice(length(r), a, hs_info_string(d, a, 0), hs_info_string(d, a, 0xA009), Int(hs_info(d, a, 0xA002, UInt32)), Int(hs_info(d, a, 6, UInt32))))
end; r)
hs_symbol_info(d, s::UInt64, k, ::Type{T}) where {T} = (o = Ref{T}(zero(T)); hs_check(d, ccall(d.f[:hsa_executable_symbol_get_info], Cint, (UInt64, Cint, Ptr{Cvoid}), s, k, o), "symbol info $k"); o[])
function hs_allocate(d, pool::UInt64, n::Integer, agent::UInt64)
	o = Ref{Ptr{Cvoid}}(C_NULL)
	hs_check(d, ccall(d.f[:hsa_amd_memory_pool_allocate], Cint, (UInt64, Csize_t, UInt32, Ref{Ptr{Cvoid}}), pool, n, 0, o), "allocation")
	hs_check(d, ccall(d.f[:hsa_amd_agents_allow_access], Cint, (UInt32, Ref{UInt64}, Ptr{UInt32}, Ptr{Cvoid}), 1, Ref(agent), C_NULL, o[]), "allow access")
	o[]
end
hs_free(d, p::Ptr{Cvoid}) = hs_check(d, ccall(d.f[:hsa_amd_memory_pool_free], Cint, (Ptr{Cvoid},), p), "free")
hs_copy(d, dst::Ptr, src::Ptr, n) = hs_check(d, ccall(d.f[:hsa_memory_copy], Cint, (Ptr{Cvoid}, Ptr{Cvoid}, Csize_t), dst, src, n), "copy")
end

# ==== ML ====
@sec ML begin
# recipe.rs 13469-14871: surrogate, predictor programs, trees, SVM, forest, Bayes, XGBoost, LightGBM, CatBoost, k-means, kNN. Budget 36,000. Parity: predictions.
end

# ==== DATAA ====
@sec DATAA begin
# recipe.rs 15440-17124: Data API, directory samples, sample tables, JPEG/PNG, prepare. Budget 45,000. Parity: prepared samples, schema.
end

# ==== DATAB ====
@sec DATAB begin
# recipe.rs 17125-18706: table decoders (SQLite, inflate, HDF5, zip, npy, JSON, XML, CSV), features, shuffle. Budget 58,000. Parity: tables.
end

end # module
