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
function with_tape end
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
# Node `index` crossing sections is Rust's 0-based one; plans/layout vectors are 1-based. Calls these stubs as:
#  IRB emit_pointers(m, backend, index, plan, reverse, io)→ModelPointers (writes GEPs to io); loops take the body first:
#   emit_fixed_loop((io, p)->…, io, index, name, count), emit_partitioned_loop((io, p)->…, io, index, name, ::PartitionedLoop);
#   accumulate_owned, native_literal, normalize_mode, integer_argument, alignment.
#  GPU graph_rows_buffer(shape, rows, element), node_context(node, rows, element), narrow(v, role)→Int32. PIR emit_* as listed in SHARED.
# definition_span(ir, name) → 1-based inclusive byte range or nothing.
Recipe.align(v, b) = (b = max(b, 1); r = v % b; r == 0 ? v : checked_add(v, b - r, "native arena alignment"))
Recipe.target_backend(t::BackendTarget) = t.backend
Recipe.artifact_extension(t::BackendTarget) = t.backend == Amd ? "hsaco" : "ptx"
function Recipe.validate_target(t::BackendTarget)
	a, w = t.backend == Amd ? ("gfx", "AMD architecture must be an exact gfx target") : ("sm_", "NVIDIA architecture must be an exact sm target")
	s = startswith(t.architecture, a) ? codeunits(t.architecture)[4:end] : UInt8[]
	require(!isempty(s) && all(c -> 0x30 <= c <= 0x39 || 0x61 <= c <= 0x7a, s), w)
end
function Recipe.native_layout(g::Graph, rows, c::Compute)
	e = bytes(c); a = max(e, 8); V, C, A = Int[], Int[], Int[]; v = x = d = 0
	for n in g.nodes
		v, x, d = align(v, a), align(x, a), align(d, a); push!(V, v); push!(C, x); push!(A, d)
		b = graph_rows_buffer(n.output, rows, e); v = checked_add(v, b, "model value arena")
		x = checked_add(x, node_context(n, rows, e), "model context arena"); d = checked_add(d, b, "model adjoint arena")
	end
	NativeLayout(V, C, A, max(v, e), max(x, e), max(d, e))
end
function Recipe.native_model_ir(g::Graph, rows, c::Compute, s::NativeSchedule)
	require(rows != 0, "native model rows must be positive")
	L = native_layout(g, rows, c); P = native_precision(c); g = deepcopy(g); ps = NodePlan[]; sb = 0; np, nq = length(g.parameters), length(g.programs)
	for (j, n) in enumerate(g.nodes)
		i = j - 1; id() = node_identity(n, i)
		require(-1 <= n.source < i, "$(id()) has invalid source node $(n.source)")
		require(-2 <= n.second < i, "$(id()) has invalid second source node $(n.second)")
		require(n.offset + n.parameters <= np, "$(id()) parameter range exceeds $np values")
		w, o = Base.Checked.mul_with_overflow(n.program_count, n.op == PPredictor ? 2 : 3); o && err("$(id()) program length overflows")
		require(n.program_offset + w <= nq, "$(id()) program range exceeds $nq values")
		t = get(g.stored, j, nothing)
		t === nothing || require(t.count == n.parameters, "$(id()) stored weight count $(t.count) does not match parameter count $(n.parameters)")
		so = align(sb, alignment("float")); t === nothing || (sb = checked_add(so, length(t.bytes), "native storage arena"))
		push!(ps, NodePlan(n, L.values[j], L.contexts[j], L.adjoints[j], t, so))
	end
	NativeModelIr(g, L, P, rows, s, ps, sb)
end
Recipe.layout_storage(m::NativeModelIr) = (s = UInt8[]; for p in m.plans
	p.stored === nothing || append!(s, zeros(UInt8, p.storage_offset - length(s)), p.stored.bytes) end; s)
function Recipe.backend_template(b::Backend, p::NativePrecision, x=nothing)
	k = x === nothing ? p.source : (x == Gfx11 ? "gfx11" : "gfx12") * p.source; k = isempty(k) ? "default" : k
	r = get(TPL, (b == Amd ? "amd:" : "nvidia:") * k, nothing); r === nothing && err("native LLVM template $(fmts(k)) is absent")
	p.model.kind == :f || return r
	a = p.model.f.arithmetic
	for s in (" addrspace(3)", ""), (f, v) in (("exp", a.exp), ("man", a.man))
		r = replace(r, "load atomic i32, ptr$s @recipe_f_$f monotonic, align 4" => "add i32 0, $v")
	end
	w = a == F16.arithmetic ? "half" : a == F32.arithmetic ? "float" : nothing
	w === nothing ? r : strip_definition(r, "recipe.round") * "define internal double @recipe.round(double %value) #1 { entry: %narrow = fptrunc double %value to $w %result = fpext $w %narrow to double ret double %result }\n"
end
Recipe.pointer_type(::Backend) = "ptr addrspace(1)"
Recipe.barrier(::Backend) = "call void @grid_barrier(i32 %threads)"
Recipe.ptr_gep(b::Backend, a, o, n) = "%$n = getelementptr i8, $(pointer_type(b)) %$a, i32 $o\n"
function Recipe.definition_span(r::AbstractString, n)
	u = codeunits(r); g = "@$n("; i = 1
	while (f = findnext("define ", r, i)) !== nothing
		s = first(f); i = s + 1; o = findnext(==(UInt8('{')), u, s); o === nothing && continue
		occursin(g, SubString(r, s, prevind(r, o))) || continue
		d = 0
		for j in o:length(u)
			c = u[j]; c == 0x7b ? (d += 1) : c == 0x7d && (d = max(d - 1, 0); d == 0 && return (s, j))
		end
		return nothing
	end
end
Recipe.strip_definition(r, n) = (x = definition_span(r, n); x === nothing ? r : r[1:prevind(r, x[1])] * r[x[2]+1:end])
function Recipe.prune_internal_definitions(r::AbstractString)
	while true
		ns = String[]
		for f in findall("define internal ", r)
			o = findnext('{', r, first(f)); o === nothing && continue
			g = SubString(r, first(f), prevind(r, o)); a = findlast('@', g); a === nothing && continue
			b = findnext('(', g, a); b === nothing || push!(ns, g[nextind(g, a):prevind(g, b)])
		end
		x = sort!(filter(!isnothing, [definition_span(r, n) for n in ns if count("@$n(", r) == 1]))
		isempty(x) && return r
		o = IOBuffer(); i = 1
		for (s, e) in x; write(o, SubString(r, i, prevind(r, s))); i = e + 1 end
		write(o, SubString(r, i)); r = String(take!(o))
	end
end
function Recipe.emit_fixed_primitives(m::NativeModelIr, b::Backend, mx::Bool, rv::Bool, tr::Bool)
	o = IOBuffer(); P = pointer_type(b); B = barrier(b); pr = m.precision; T = pr.model_type; al = alignment(T); R = m.rows
	lit = (v, t) -> native_literal(pr.model, t, v); ps(x...) = join(("$P $y" for y in x), ", ")
	is(x...) = join(("i32 $y" for y in x), ", "); tl(t) = is(t.m, t.n, t.k)
	gl(o, a, v, s, p) = print(o, "$a = getelementptr inbounds $T, $P $s, i32 $p\n$v = load $T, $P $a, align $al\n")
	st(o, x, v, r, p) = print(o, "%$x.output.ptr = getelementptr inbounds $T, $P $v, i32 $p\nstore $T $r, $P %$x.output.ptr, align $al\n")
	for j in (rv ? reverse(eachindex(m.plans)) : eachindex(m.plans))
		i = j - 1; pl = m.plans[j]; n = pl.node; q = emit_pointers(m, b, i, pl, rv, o); k = n.op
		S, W, V, X, D, SA, SE, SEA = q.source, q.weights, q.value, q.context, q.delta, q.source_adjoint, q.second, q.second_adjoint
		ic, il, oc, ol, oe, ie, a1 = n.input.channels, n.input.length, n.output.channels, n.output.length, elements(n.output), elements(n.input), n.argument[1]
		ce(r) = checked_mul(R, oe, r)
		sch(v, w) = (t = v[j]; t === nothing ? err("native $w schedule is absent") : t)
		rl() = (require(n.argument[2] == 0.0 || n.argument[2] == 1.0, "contraction ReLU flag is invalid"); n.argument[2] == 1.0)
		function code(w, x)
			e = n.program_offset + n.program_count * w
			e <= length(m.graph.programs) || err("node $i $x program range is invalid"); m.graph.programs[n.program_offset+1:e]
		end
		if k == PContraction && !rv
			t = sch(m.schedule.contractions, "contraction").forward; r = rl()
			print(o, "call void @contraction_forward_body( $(ps(S, W, V, S)), $(is("%rows", ic, il, oc, ol, integer_argument(a1, "contraction kernel"))), i1 true, i1 $r, i1 false, i1 false, i1 false, $(tl(t)), i32 %threads )\n")
		elseif k == PContraction
			t = sch(m.schedule.contractions, "contraction"); r = rl(); kn = integer_argument(a1, "contraction kernel"); c = kn <= 1
			ac = any(z -> z.node.source == n.source || z.node.second == n.source, m.plans[j+1:end])
			print(o, "call void @contraction_reverse_body( $(ps(S, W, V, D, SA, "%gradient")), i1 $(!c), i1 true, i1 $r, i1 $mx, $(is("%rows", ic, il, oc, ol, kn, pl.node.offset)), $(tl(t.gradient)), $(tl(t.previous)), i32 %threads )\n")
			c && print(o, "call void @contraction_forward_body( $(ps(D, W, SA, V)), $(is("%rows", oc, ol, ic, il, 0)), i1 false, i1 $r, i1 true, i1 true, i1 $ac, $(tl(t.previous)), i32 %threads )\n")
		elseif k == PPool && !rv
			z = integer_argument(a1, "pool size")
			emit_fixed_loop((o, p) -> print(o, "call void @pool_forward_body( $(ps(S, V, X)), $(is(p, ie, oe, z, ic)) )\n"), o, i, "pool", ce("pool output count"))
		elseif k == PPool
			x = "%n$i.pool.reverse"
			emit_fixed_loop(o, i, "pool.reverse", ce("pool reverse count")) do o, p
				print(o, replace("¤context.ptr = getelementptr inbounds i64, $P $X, i32 $p\n¤context.index.wide = load i64, $P ¤context.ptr, align 8\n¤context.index = trunc i64 ¤context.index.wide to i32\n¤delta.ptr = getelementptr inbounds $T, $P $D, i32 $p\n¤delta.value = load $T, $P ¤delta.ptr, align $al\n¤source.adjoint.ptr = getelementptr inbounds $T, $P $SA, i32 ¤context.index\n¤source.adjoint.value = load $T, $P ¤source.adjoint.ptr, align $al\n¤source.adjoint.sum = call $T @recipe.add($T ¤source.adjoint.value, $T ¤delta.value)\nstore $T ¤source.adjoint.sum, $P ¤source.adjoint.ptr, align $al\n", "¤" => x * "."))
			end
		elseif k == PAttention
			t = sch(m.schedule.attention, "attention"); f = "attention_$(rv ? "reverse" : "forward")$(mx && t.m == ol ? "_matrix" : "")_body"
			print(o, "call void @$f( $(rv ? ps(S, V, X, D, SA) : ps(S, W, V, X)), $(is("%rows", oe, integer_argument(a1, "attention heads"), oc)), $(tl(t)), i32 %threads )\n")
		elseif k == PScan && !rv
			t = sch(m.schedule.contractions, "scan").forward
			print(o, "call void @scan_forward_body( $(ps(S, W, V, X)), $(is("%rows", ic, il, oc, integer_argument(a1, "scan gates"))), $(tl(t)), i32 %threads )\n")
		elseif k == PScan
			t = sch(m.schedule.contractions, "scan")
			print(o, "call void @scan_reverse_body( $(ps(S, W, V, X, D, SA, "%gradient")), i1 true, $(is("%rows", ic, il, oc, integer_argument(a1, "scan gates"), n.parameters, pl.node.offset)), $(tl(t.gradient)), $(tl(t.previous)), i32 %threads )\n")
		elseif k == PElementwise
			x = rv ? "n$i.scalar.reverse" : "n$i.scalar"; cn = ce(rv ? "scalar reverse count" : "scalar output count"); fs = "%$x.first"
			cx = ScalarContext(value_type=T, pointer_type=P, alignment=al, first=fs, second=SE == S ? fs : "%$x.second", weights=W, prefix=x, literal=lit)
			cd = code(3, rv ? "scalar reverse" : "scalar"); fw = emit_scalar_forward(cd, cx)
			ld(o, p) = (gl(o, "%$x.first.ptr", fs, S, p); SE == S || gl(o, "%$x.second.ptr", "%$x.second", SE, p))
			if !rv
				emit_fixed_loop((o, p) -> (ld(o, p); print(o, fw.code); st(o, x, V, fw.value, p)), o, i, "scalar", cn)
			else
				rc = emit_scalar_reverse(cd, cx, "%$x.incoming"); gs = Tuple{Int,String}[(a, v) for (a, v) in rc.parameter_adjoint]
				function bd(o, p)
					ld(o, p); gl(o, "%$x.incoming.ptr", "%$x.incoming", D, p); print(o, fw.code, rc.code); fa = "%$x.first.adjoint.ptr"
					print(o, "$fa = getelementptr inbounds $T, $P $SA, i32 $p\n")
					if n.second != -2
						sa = "%$x.second.adjoint.ptr"
						print(o, accumulate_owned(fa, rc.first_adjoint, T, P, "$x.first.owned"), "$sa = getelementptr inbounds $T, $P $SEA, i32 $p\n", accumulate_owned(sa, rc.second_adjoint, T, P, "$x.second.owned"))
					else
						print(o, "%$x.combined = call $T @recipe.add($T $(rc.first_adjoint), $T $(rc.second_adjoint))\n", accumulate_owned(fa, "%$x.combined", T, P, "$x.combined.owned"))
					end
				end
				if isempty(gs)
					emit_fixed_loop(bd, o, i, "scalar.reverse", cn)
				else
					pa = max(min(cn, NATIVE_SCALAR_PARTITIONS), 1)
					emit_partitioned_loop(bd, o, i, "scalar.reverse", PartitionedLoop(count=cn, partitions=pa, columns=n.parameters, value_type=T, pointer_type=P, scratch=X, zero=lit(0.0, T), gradients=gs))
					c = narrow(n.parameters, "scalar gradient columns"); f = narrow(pl.node.offset, "scalar gradient offset")
					print(o, B, "call void @reduce_rows($P $X, $P %gradient, $(is(pa, c, c, 0, f, "%threads")))\n")
				end
			end
		elseif k == PPredictor && !rv
			cn = ce("predictor output count"); lc = integer_argument(a1, "predictor locals"); x = "n$i.predictor"; cd = code(2, "predictor")
			lc < 0 && err("predictor locals exceed usize")
			fw = emit_predictor_forward(cd, Int(lc), PredictorContext(value_type=T, pointer_type=P, alignment=al, input=S, row="%$x.row", features=ie, weights=W, offset=n.offset, parameters=n.parameters, prefix=x, literal=lit))
			emit_fixed_loop((o, p) -> (print(o, "%$x.row = udiv i32 $p, $oe\n", fw.code); st(o, x, V, fw.value, p)), o, i, "predictor", cn)
		elseif k == PNormalize
			cn = ce(rv ? "normalize reverse count" : "normalize output count"); md = normalize_mode(a1); x = rv ? "n$i.normalize.reverse" : "n$i.normalize"
			if !rv
				md != MEvaluation && (tr || md in (MLayer, MRms)) && print(o, nstats(m, b, i, n, q, md), B)
				emit_fixed_loop(o, i, "normalize", cn) do o, p
					gl(o, "%$x.source.ptr", "%$x.source.value", S, p)
					f = emit_normalize(NormalizeContext(value_type=T, pointer_type=P, alignment=al, source_value="%$x.source.value", context=X, rows="%rows", channels=oc, length=ol, mode=md, prefix=x), p)
					print(o, f.code); st(o, x, V, f.value, p)
				end
			else
				rx(y) = NormalizeReverseContext(value_type=T, pointer_type=P, alignment=al, state_type=pr.state_type, state_zero=native_literal(pr.state, pr.state_type, 0.0), context=X, rows="%rows", channels=oc, length=ol, mode=md, prefix=y)
				md != MEvaluation && print(o, emit_normalize_reverse_stats(rx("$x.stats"), D, V), B)
				emit_fixed_loop(o, i, "normalize.reverse", cn) do o, p
					gl(o, "%$x.delta.ptr", "%$x.delta.value", D, p); gl(o, "%$x.output.ptr", "%$x.output.value", V, p)
					f = emit_normalize_reverse(rx(x), p, "%$x.delta.value", "%$x.output.value"); sp = "%$x.source.adjoint.ptr"
					print(o, f.code, "$sp = getelementptr inbounds $T, $P $SA, i32 $p\n", accumulate_owned(sp, f.contribution, T, P, "$x.owned"))
				end
			end
		end
		print(o, B)
	end
	String(take!(o))
end
# Group statistics accumulate in the state format; only the finished mean and scale are encoded into the model format.
function nstats(m::NativeModelIr, b, i, n, q, md)
	P = pointer_type(b); pr = m.precision; T = pr.model_type; U = pr.state_type; al = alignment(T); f = "n$i.normalize.stats"
	E, L, C = map((elements(n.output), n.output.length, n.output.channels), ("element count exceeds", "length exceeds", "channels exceed")) do v, w
		v > typemax(Int32) ? err("normalization $w i32") : v
	end
	md == MEvaluation && return ""
	z = native_literal(pr.state, U, 0.0); S, X = q.source, q.context; g = "%$f.group"; gm = md == MBatch ? string(C) : "%$f.groups"
	o = IOBuffer()
	print(o, md == MBatch ? "%$f.items = mul i32 %rows, $L\n" : "%$f.groups = mul i32 %rows, $L\n%$f.items = add i32 0, $C\n")
	ix(h) = (r = "%$f.$h"; (a, c) = md == MBatch ? ("$r.p", g) : (g, "$r.p"); "$r.row = udiv i32 $a, $L\n$r.position = urem i32 $a, $L\n$r.row.base = mul i32 $r.row, $E\n$r.channel.base = mul i32 $c, $L\n$r.local = add i32 $r.channel.base, $r.position\n$r.index = add i32 $r.row.base, $r.local\n")
	d = md == MRms ? "¤variance.value" : "¤variance.centered"; sm = md == MRms ? native_literal(pr.model, T, 0.0) : "¤mean.stored"
	print(o, replace("br label ¤entry\n§entry:\nbr label ¤group.loop\n§group.loop:\n$g = phi i32 [ %tid, ¤entry ], [ ¤group.next, ¤store ]\n¤group.more = icmp ult i32 $g, $gm\nbr i1 ¤group.more, label ¤mean.loop, label ¤done\n§mean.loop:\n¤mean.p = phi i32 [ 0, ¤group.loop ], [ ¤mean.next, ¤mean.step ]\n¤mean.sum = phi $U [ $z, ¤group.loop ], [ ¤mean.sum.next, ¤mean.step ]\n¤mean.more = icmp ult i32 ¤mean.p, ¤items\nbr i1 ¤mean.more, label ¤mean.step, label ¤variance.loop\n§mean.step:\n$(ix("mean"))¤mean.ptr = getelementptr inbounds $T, $P $S, i32 ¤mean.index\n¤mean.model = load $T, $P ¤mean.ptr, align $al\n¤mean.value = call $U @recipe.state.from.model($T ¤mean.model)\n¤mean.sum.next = call $U @recipe.state.add($U ¤mean.sum, $U ¤mean.value)\n¤mean.next = add i32 ¤mean.p, 1\nbr label ¤mean.loop\n§variance.loop:\n¤variance.p = phi i32 [ 0, ¤mean.loop ], [ ¤variance.next, ¤variance.step ]\n¤variance.sum = phi $U [ $z, ¤mean.loop ], [ ¤variance.sum.next, ¤variance.step ]\n¤items.value = call $U @recipe.state.from.u32(i32 ¤items)\n¤mean = call $U @recipe.state.div($U ¤mean.sum, $U ¤items.value)\n¤variance.more = icmp ult i32 ¤variance.p, ¤items\nbr i1 ¤variance.more, label ¤variance.step, label ¤store\n§variance.step:\n$(ix("variance"))¤variance.ptr = getelementptr inbounds $T, $P $S, i32 ¤variance.index\n¤variance.model = load $T, $P ¤variance.ptr, align $al\n¤variance.value = call $U @recipe.state.from.model($T ¤variance.model)\n¤variance.centered = call $U @recipe.state.sub($U ¤variance.value, $U ¤mean)\n¤variance.square = call $U @recipe.state.mul($U $d, $U $d)\n¤variance.sum.next = call $U @recipe.state.add($U ¤variance.sum, $U ¤variance.square)\n¤variance.next = add i32 ¤variance.p, 1\nbr label ¤variance.loop\n§store:\n¤variance = call $U @recipe.state.div($U ¤variance.sum, $U ¤items.value)\n¤adjusted = call $U @recipe.state.add($U ¤variance, $U $(native_literal(pr.state, U, n.argument[2])))\n¤deviation = call $U @recipe.state.sqrt($U ¤adjusted)\n¤scale.state = call $U @recipe.state.div($U $(native_literal(pr.state, U, 1.0)), $U ¤deviation)\n¤mean.stored = call $T @recipe.model.from.state($U ¤mean)\n¤scale = call $T @recipe.model.from.state($U ¤scale.state)\n¤mean.context.ptr = getelementptr inbounds $T, $P $X, i32 $g\n¤scale.index = add i32 $gm, $g\n¤scale.ptr = getelementptr inbounds $T, $P $X, i32 ¤scale.index\nstore $T $sm, $P ¤mean.context.ptr, align $al\nstore $T ¤scale, $P ¤scale.ptr, align $al\n¤group.next = add i32 $g, %threads\nbr label ¤group.loop\n§done:\n", "¤" => "%$f.", "§" => "$f."))
	String(take!(o))
end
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
# Loop builders also accept Julia do blocks. Node indices are zero-based.
# Uses IRA backend_template pointer_type barrier ptr_gep prune_internal_definitions emit_fixed_primitives(m, b, matrix, reverse, training);
# QUANT spec(::StorageFormat) → nothing | s (s.codec s.block), nf4_codebook, Recipe.QUANT.quant(codec) → q (q.name q.block
# q.stride q.native), Recipe.QUANT.qtable(q.native) → nothing | (name, definition), Recipe.QUANT.decode(q.native, ops) → value;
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
Recipe.alignment(t) = t == "double" ? 8 : t in ("float", "i32") ? 4 : t in ("i16", "half") ? 2 : 1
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
	d = n.second >= 0 ? g("values", L.values[n.second+1], "second") : n.second == -1 ? "%samples" : s
	g("values", p.value, "value"); g("contexts", p.context, "context"); r && g("adjoints", p.adjoint, "delta")
	g("weights", checked_mul(n.offset, bytes(m.precision.model), "native parameter offset"), "weights")
	a = r && n.source >= 0 ? g("adjoints", L.adjoints[n.source+1], "source.adjoint") : "%input_adjoint"
	ModelPointers(s, d, "%$x.value", "%$x.context", "%$x.delta", "%$x.weights", a, r && n.second >= 0 ? g("adjoints", L.adjoints[n.second+1], "second.adjoint") : r && n.second == -1 ? "%input_adjoint" : a)
end
"Stored weight → (spec, quantization)."
qf(s) = (p = spec(s.format); p === nothing && err("native quantized format $(Int(s.format.code)) is unavailable"); (p, Recipe.QUANT.quant(p.codec)))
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
			t = Recipe.QUANT.qtable(q.native); k = q.block
			t === nothing || t[1] in tabs || (print(io, t[2]); push!(tabs, t[1]))
			qdef(io, m, b, q.name, "%blocks = udiv i32 %columns, $k\n%row.base = mul i32 %row, %blocks\n%block.local = udiv i32 %column, $k\n%block.index = add i32 %row.base, %block.local\n%block.offset = mul i32 %block.index, $(q.stride)\n%block = getelementptr inbounds i8, $P %matrix, i32 %block.offset\n%local.i32 = urem i32 %column, $k\n%local = zext i32 %local.i32 to i64\n", o -> Recipe.QUANT.decode(q.native, o))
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
Recipe.emit_partitioned_loop(body::Function, io::IO, i, nm, s) = emit_partitioned_loop(io, i, nm, s, body)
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
Recipe.emit_fixed_loop(body::Function, io::IO, i, nm, n) = emit_fixed_loop(io, i, nm, n, body)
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
# For other sections (Recipe.QUANT.x): quant(codec::Symbol) → Rust Quantization row (codec family bits variants block stride name
# native); spec(f) → nothing | (codec, block, stride); decode(native, ops) = NativeDequant::decode; qtable(native) → nothing |
# (name, def) = NativeDequant::table + NativeQuantTable::definition; grids IQ1 IQ2_XXS IQ2_XS IQ2_S IQ3_XXS IQ3_S IQ4 NF4.
# native = (f = QIR decoder, a = its trailing args). NF4 uses its own table. Layouts live in QIR:
# ScalarLayout sign exp man variant; Iq4Layout sign exp man xs table_name table; Iq1Layout man exp sign medium table_name table;
# IqLayout man exp sign packing ∈ (:S, :Xs, :Xxs) table_name table. Uses Recipe.QIR.HostQuantOps(block bytes, 0-based index).
const F = Float32
tk(x::Float32) = (i = reinterpret(Int32, x); i ⊻ ((((i >> 31) % UInt32) >> 1) % Int32))
tk(x::Float64) = (i = reinterpret(Int64, x); i ⊻ ((((i >> 63) % UInt64) >> 1) % Int64))
"Rust min_by / max_by with total_cmp on f(i): first minimum, last maximum."
fm(f, r) = (b = first(r); k = tk(f(b)); for i in r; t = tk(f(i)); t < k && (b = i; k = t) end; b)
lm(f, r) = (b = first(r); k = tk(f(b)); for i in r; t = tk(f(i)); t >= k && (b = i; k = t) end; b)
sm(f, r) = foldl((a, i) -> a + f(i), r; init=-0f0)
qr(x) = F((reinterpret(Int32, x + 12582912f0) & Int32(8388607)) - Int32(4194304))
cl(x, a, b) = fmin(fmax(x, F(a)), F(b))
u8(x) = rs(UInt8, x); i8(x) = rs(Int8, x)
r16(p, i) = UInt16(p[i+1]) | UInt16(p[i+2]) << 8
w16!(p, i, v) = (p[i+1] = v % UInt8; p[i+2] = (v >> 8) % UInt8)
r32(p, i) = UInt32(r16(p, i)) | UInt32(r16(p, i + 2)) << 16
w32!(p, i, v) = (w16!(p, i, v % UInt16); w16!(p, i + 2, (v >> 16) % UInt16))
le(x) = reinterpret(UInt8, [x])
pmax(v) = foldl((m, x) -> x > m ? x : m, v; init=0f0)

function Recipe.quantization(c::Integer)
	c = UInt16(c)
	f, b, v = c >> 12, c % UInt8, Int(c >> 8 & 15)
	s = f == 0 ? ("_0", "_1", "_NF", "_K", "_K_S", "_K_M", "_K_L") : f == 1 ? ("", "_XXS", "_XS", "_S", "_M", "_NL") : ()
	v < length(s) ? (f == 0 ? "Q" : "IQ") * "$b" * s[v+1] : "quantization code $c"
end
function Recipe.fp16(x::Float32)
	b = reinterpret(UInt32, x); s = UInt16(b >> 16 & 0x8000); e = Int32(b >> 23 & 0xff) - Int32(112); m = b & 0x7fffff
	if e <= 0
		e < -10 && return s
		v = (m | 0x800000) >> (1 - e); return s | ((v + 0xfff + (v >> 13 & 1)) >> 13) % UInt16
	end
	e >= 31 && return s | 0x7c00 | UInt16(m != 0)
	r = m + 0xfff + (m >> 13 & 1)
	r & 0x800000 != 0 ? s | UInt16(min(e + 1, 31)) << 10 : s | UInt16(e) << 10 | (r >> 13) % UInt16
end
function Recipe.unfp16(h::UInt16)
	s = UInt32(h & 0x8000) << 16; e = UInt32(h >> 10 & 31); m = UInt32(h & 1023)
	reinterpret(F, e == 0 ? (m == 0 ? s : (k = leading_zeros(m) - 21; s | UInt32(113 - k) << 23 | (m << (k + 13) & 0x7fffff))) :
		e == 31 ? s | 0x7f800000 | m << 13 : s | (e + 0x70) << 23 | m << 13)
end
Recipe.put_half(o, v) = (h = fp16(F(v)); push!(o, h % UInt8, (h >> 8) % UInt8))
Recipe.half(b) = unfp16(UInt16(b[begin]) | UInt16(b[begin+1]) << 8)

function qkx2(x, w, L, (r0, r1, rn), mad, c)
	n = length(x); lo = hi = x[1]; sw = w[1]; sx = w[1] * x[1]
	for i in 2:n; x[i] < lo && (lo = x[i]); x[i] > hi && (hi = x[i]); sw += w[i]; sx += w[i] * x[i] end
	lo > 0 && (lo = 0f0)
	hi == lo && (fill!(c, 0); return (0f0, -lo))
	er(s, m, q) = (e = 0f0; for i in 1:n; d = s * F(q[i]) + m - x[i]; e += w[i] * (mad ? abs(d) : d * d) end; e)
	iv = F(L) / (hi - lo); sc = 1 / iv
	for i in 1:n; c[i] = u8(cl(qr(iv * (x[i] - lo)), 0, L)) end
	be = er(sc, lo, c); t = zeros(UInt8, n)
	for s in 0:rn
		iv = (r0 + r1 * F(s) + F(L)) / (hi - lo); sl = sl2 = sxl = 0f0
		for i in 1:n; t[i] = u8(cl(qr(iv * (x[i] - lo)), 0, L)); q = F(t[i]); sl += w[i] * q; sl2 += w[i] * q * q; sxl += w[i] * q * x[i] end
		dn = sw * sl2 - sl * sl
		if dn > 0
			cs = (sw * sxl - sx * sl) / dn; cm = (sl2 * sx - sl * sxl) / dn
			cm > 0 && (cm = 0f0; cs = sxl / sl2)
			e = er(cs, cm, t); e < be && (copyto!(c, t); be = e; sc = cs; lo = cm)
		end
	end
	(sc, -lo)
end
"Rust q3 (L = 4, offset codes, one refinement form) and qx (L levels, ±0.1 steps)."
function q3(x, c)
	mx = ab = 0f0; for v in x; a = abs(v); a > ab && (ab = a; mx = v) end
	ab < 1f-15 && (fill!(c, 0); return 0f0)
	iv = -4f0 / mx; slx = sl2 = 0f0
	for i in eachindex(x); q = cl(qr(iv * x[i]), -4, 3); c[i] = i8(q); w = x[i] * x[i]; slx += w * x[i] * q; sl2 += w * q * q end
	for _ in 1:5
		ch = 0
		for i in eachindex(x)
			v = x[i]; q = F(c[i]); w = v * v; rx = slx - w * v * q
			if rx > 0
				r2 = sl2 - w * q * q; d = cl(qr(v * r2 / rx), -4, 3)
				if d != q
					rx += w * v * d; r2 += w * d * d
					r2 > 0 && rx * rx * sl2 > slx * slx * r2 && (c[i] = i8(d); slx = rx; sl2 = r2; ch += 1)
				end
			end
		end
		ch == 0 && break
	end
	c .+= Int8(4)
	sl2 > 0 ? slx / sl2 : 0f0
end
function qxl(x, L, c)
	mx = ab = 0f0; for v in x; a = abs(v); a > ab && (ab = a; mx = v) end
	ab < 1f-15 && (fill!(c, 0); return 0f0)
	f(iv, v) = cl(qr(iv * v), -L, L - 1)
	iv = -F(L) / mx; slx = sl2 = 0f0
	for i in eachindex(x); s = f(iv, x[i]); c[i] = i8(s) + Int8(L); w = x[i] * x[i]; slx += w * x[i] * s; sl2 += w * s * s end
	sc = sl2 == 0 ? 0f0 : slx / sl2; be = sc * slx
	for s in -9:9
		s == 0 && continue
		iv = -(F(L) + 0.1f0 * F(s)) / mx; slx = sl2 = 0f0
		for v in x; q = f(iv, v); w = v * v; slx += w * v * q; sl2 += w * q * q end
		if sl2 > 0 && slx * slx > be * sl2
			for i in eachindex(x); c[i] = i8(f(iv, x[i])) + Int8(L) end
			sc = slx / sl2; be = sc * slx
		end
	end
	sc
end
ks(m, b) = b < 4 ? (m[b+1] & 63, m[b+5] & 63) : ((m[b+5] & 15) | (m[b-3] >> 6) << 4, (m[b+5] >> 4) | (m[b+1] >> 6) << 4)

const IQ3_XXS = UInt16[
	0,2,4,9,11,15,16,18,25,34,59,61,65,67,72,74,81,85,88,90,
	97,108,120,128,130,132,137,144,146,153,155,159,169,175,189,193,199,200,202,213,
	248,267,287,292,303,315,317,321,327,346,362,413,436,456,460,462,483,497,513,515,
	520,522,529,531,536,538,540,551,552,576,578,585,592,594,641,643,648,650,657,664,
	698,704,706,720,729,742,758,769,773,808,848,852,870,889,901,978,992,1024,1026,1033,
	1035,1040,1042,1046,1049,1058,1089,1091,1093,1096,1098,1105,1112,1139,1143,1144,1152,1154,1161,1167,
	1168,1170,1183,1184,1197,1217,1224,1228,1272,1276,1309,1323,1347,1367,1377,1404,1473,1475,1486,1509,
	1537,1544,1546,1553,1555,1576,1589,1594,1600,1602,1616,1625,1636,1638,1665,1667,1672,1685,1706,1722,
	1737,1755,1816,1831,1850,1856,1862,1874,1901,1932,1950,1971,2011,2032,2052,2063,2077,2079,2091,2095,
	2172,2192,2207,2208,2224,2230,2247,2277,2308,2345,2356,2389,2403,2424,2501,2504,2506,2520,2570,2593,
	2616,2624,2630,2646,2669,2700,2714,2746,2754,2795,2824,2835,2839,2874,2882,2905,2984,3028,3042,3092,
	3108,3110,3124,3153,3185,3215,3252,3288,3294,3364,3397,3434,3483,3523,3537,3587,3589,3591,3592,3610,
	3626,3670,3680,3722,3749,3754,3776,3789,3803,3824,3857,3873,3904,3906,3924,3992,
]
const IQ3_S = UInt16[
	0,1,2,5,7,8,9,10,12,14,16,17,21,27,32,34,37,39,41,43,
	48,50,57,60,63,64,65,66,68,72,73,77,80,83,87,89,93,100,113,117,
	122,128,129,133,135,136,139,142,145,149,152,156,162,165,167,169,171,184,187,195,
	201,205,208,210,217,219,222,228,232,234,247,249,253,256,267,271,273,276,282,288,
	291,297,312,322,324,336,338,342,347,353,357,359,374,379,390,393,395,409,426,441,
	448,450,452,464,466,470,475,488,492,512,513,514,516,520,521,523,525,527,528,530,
	537,540,542,556,558,561,570,576,577,579,582,584,588,593,600,603,609,616,618,632,
	638,640,650,653,655,656,660,666,672,675,685,688,698,705,708,711,712,715,721,727,
	728,732,737,754,760,771,773,778,780,793,795,802,806,808,812,833,840,843,849,856,
	858,873,912,916,919,932,934,961,963,968,970,977,989,993,1010,1016,1024,1025,1027,1029,
	1031,1032,1034,1036,1038,1041,1043,1047,1048,1050,1057,1059,1061,1064,1066,1079,1080,1083,1085,1088,
	1090,1096,1099,1103,1106,1109,1113,1116,1122,1129,1153,1156,1159,1169,1171,1176,1183,1185,1195,1199,
	1209,1212,1216,1218,1221,1225,1234,1236,1241,1243,1250,1256,1270,1281,1287,1296,1299,1306,1309,1313,
	1338,1341,1348,1353,1362,1375,1376,1387,1400,1408,1410,1415,1425,1453,1457,1477,1481,1494,1496,1507,
	1512,1538,1545,1547,1549,1551,1554,1561,1563,1565,1570,1572,1575,1577,1587,1593,1601,1603,1605,1612,
	1617,1619,1632,1648,1658,1662,1664,1674,1680,1690,1692,1704,1729,1736,1740,1745,1747,1751,1752,1761,
	1763,1767,1773,1787,1795,1801,1806,1810,1817,1834,1840,1844,1857,1864,1866,1877,1882,1892,1902,1915,
	1934,1953,1985,1987,2000,2002,2013,2048,2052,2058,2064,2068,2071,2074,2081,2088,2104,2114,2119,2121,
	2123,2130,2136,2141,2147,2153,2157,2177,2179,2184,2189,2193,2203,2208,2223,2226,2232,2244,2249,2251,
	2256,2258,2265,2269,2304,2306,2324,2335,2336,2361,2373,2375,2385,2418,2443,2460,2480,2504,2509,2520,
	2531,2537,2562,2568,2572,2578,2592,2596,2599,2602,2614,2620,2625,2627,2629,2634,2641,2650,2682,2688,
	2697,2707,2712,2718,2731,2754,2759,2760,2775,2788,2793,2805,2811,2817,2820,2832,2842,2854,2890,2902,
	2921,2923,2978,3010,3012,3026,3081,3083,3085,3097,3099,3120,3136,3152,3159,3188,3210,3228,3234,3245,
	3250,3256,3264,3276,3281,3296,3349,3363,3378,3392,3395,3420,3440,3461,3488,3529,3531,3584,3588,3591,
	3600,3602,3614,3616,3628,3634,3650,3657,3668,3683,3685,3713,3716,3720,3726,3729,3736,3753,3778,3802,
	3805,3819,3841,3845,3851,3856,3880,3922,3938,3970,3993,4032,
]
const IQ2_XXS = UInt16[
	0,2,5,8,10,17,20,32,34,40,42,65,68,80,88,97,100,128,130,138,
	162,257,260,272,277,320,388,408,512,514,546,642,1025,1028,1040,1057,1060,1088,1090,1096,
	1120,1153,1156,1168,1188,1280,1282,1288,1312,1350,1385,1408,1425,1545,1552,1600,1668,1700,2048,2053,
	2056,2068,2088,2113,2116,2128,2130,2184,2308,2368,2562,2580,4097,4100,4112,4129,4160,4192,4228,4240,
	4245,4352,4360,4384,4432,4442,4480,4644,4677,5120,5128,5152,5157,5193,5248,5400,5474,5632,5654,6145,
	6148,6160,6208,6273,6400,6405,6560,6737,8192,8194,8202,8260,8289,8320,8322,8489,8520,8704,8706,9217,
	9220,9232,9280,9302,9472,9537,9572,9872,10248,10272,10388,10820,16385,16388,16400,16408,16417,16420,16448,16456,
	16470,16480,16513,16516,16528,16640,16672,16737,16768,16773,16897,16912,16968,16982,17000,17408,17416,17440,17536,17561,
	17682,17700,17920,18433,18436,18448,18496,18501,18688,18776,18785,18818,19013,19088,20480,20488,20497,20505,20512,20608,
	20616,20740,20802,20900,21137,21648,21650,21770,22017,22100,22528,22545,22553,22628,22848,23048,24580,24592,24640,24680,
	24832,24917,25112,25184,25600,25605,25872,25874,25988,26690,32768,32770,32778,32833,32898,33028,33048,33088,33297,33793,
	33796,33808,33813,33856,33888,34048,34118,34196,34313,34368,34400,34818,35076,35345,36868,36880,36900,36928,37025,37142,
	37248,37445,37888,37922,37956,38225,39041,39200,40962,41040,41093,41225,41472,42008,43088,43268,
]
const IQ2_XS = UInt16[
	0,2,5,8,10,17,20,22,25,32,34,37,40,65,68,70,73,80,82,85,
	88,97,100,128,130,133,136,145,148,153,160,257,260,262,265,272,274,277,280,282,
	289,292,320,322,325,328,337,340,352,360,385,388,400,512,514,517,520,529,532,544,
	577,580,592,597,640,650,1025,1028,1030,1033,1040,1042,1045,1048,1057,1060,1088,1090,1093,1096,
	1105,1108,1110,1120,1153,1156,1168,1280,1282,1285,1288,1297,1300,1312,1345,1348,1360,1377,1408,1537,
	1540,1552,1574,1600,1602,1668,2048,2050,2053,2056,2058,2065,2068,2080,2085,2113,2116,2128,2136,2176,
	2208,2218,2305,2308,2320,2368,2433,2441,2560,2592,2600,2710,2720,4097,4100,4102,4105,4112,4114,4117,
	4120,4129,4132,4160,4162,4165,4168,4177,4180,4192,4202,4225,4228,4240,4352,4354,4357,4360,4369,4372,
	4384,4417,4420,4432,4480,4500,4502,4609,4612,4614,4624,4672,4704,5120,5122,5125,5128,5137,5140,5152,
	5185,5188,5193,5200,5220,5248,5377,5380,5392,5440,5632,5652,5705,6145,6148,6160,6162,6208,6228,6278,
	6400,6405,6502,6737,6825,8192,8194,8197,8200,8202,8209,8212,8224,8257,8260,8272,8320,8352,8449,8452,
	8464,8512,8520,8549,8704,8738,8832,8872,9217,9220,9232,9257,9280,9472,9537,9554,9625,9729,9754,9894,
	10240,10248,10250,10272,10325,10376,10402,10600,10640,10760,10784,10882,10888,10890,16385,16388,16390,16393,16400,16402,
	16405,16408,16417,16420,16448,16450,16453,16456,16458,16465,16468,16480,16485,16513,16516,16528,16640,16642,16645,16648,
	16657,16660,16672,16705,16708,16720,16768,16773,16802,16897,16900,16912,16914,16937,16960,17408,17410,17413,17416,17425,
	17428,17433,17440,17473,17476,17488,17536,17556,17665,17668,17680,17700,17728,17818,17920,17930,17988,18000,18433,18436,
	18448,18496,18501,18516,18530,18688,18705,18756,18768,18793,18948,20480,20482,20485,20488,20497,20500,20512,20520,20545,
	20548,20560,20608,20737,20740,20752,20757,20800,20802,20992,21060,21162,21505,21508,21520,21537,21568,21600,21633,21665,
	21760,21768,21888,21896,22049,22120,22177,22528,22548,22593,22608,22681,22810,22848,22850,23173,24577,24580,24592,24640,
	24660,24674,24710,24745,24832,25124,25162,25234,25600,25622,25872,25920,25925,26020,26625,26730,26917,27142,27220,27234,
	32768,32770,32773,32776,32785,32788,32800,32810,32833,32836,32848,32896,32898,32936,32938,33025,33028,33030,33040,33088,
	33105,33113,33280,33312,33408,33410,33440,33448,33793,33796,33808,33810,33813,33856,33888,33929,34048,34116,34213,34328,
	34410,34816,34824,34853,34906,34944,34946,34984,35078,35362,35456,35464,35478,35496,36865,36868,36880,36928,36950,36996,
	37120,37154,37220,37462,37513,37888,37893,37956,37968,37976,38185,38288,38290,38465,38993,39078,39241,39445,39520,40960,
	40962,40968,40970,40992,41002,41120,41297,41305,41382,41472,41474,41480,41514,41600,41632,42048,42133,42597,42648,43018,
	43040,43042,43048,43168,43176,43268,43396,43398,43560,43562,43665,43690,
]
const IQ1 = UInt16[
	0,2,5,8,10,17,21,32,34,40,42,69,81,84,86,101,128,130,136,138,
	149,160,162,168,170,260,261,273,276,278,281,282,293,321,326,329,338,341,346,353,
	356,358,360,389,401,404,406,421,512,514,520,522,533,544,546,552,554,581,593,601,
	612,617,640,642,648,650,657,661,665,672,674,680,682,1041,1044,1046,1061,1089,1097,1109,
	1114,1124,1125,1169,1177,1189,1281,1284,1285,1286,1301,1304,1306,1321,1344,1349,1354,1360,1361,1364,
	1365,1366,1369,1376,1378,1381,1384,1386,1409,1425,1429,1432,1434,1441,1444,1445,1446,1449,1556,1561,
	1601,1604,1616,1618,1621,1624,1632,1633,1638,1641,1669,1681,1684,1689,2048,2050,2056,2058,2069,2080,
	2082,2088,2090,2117,2129,2134,2149,2176,2178,2184,2186,2197,2208,2210,2216,2218,2309,2321,2324,2329,
	2340,2341,2369,2384,2385,2389,2401,2404,2409,2449,2452,2454,2457,2469,2560,2562,2568,2570,2581,2592,
	2594,2600,2602,2629,2641,2649,2657,2661,2688,2690,2693,2696,2698,2709,2720,2722,2728,2730,4112,4113,
	4116,4121,4132,4133,4161,4164,4176,4181,4184,4193,4196,4197,4201,4241,4244,4246,4257,4261,4353,4356,
	4358,4361,4368,4370,4373,4376,4385,4388,4393,4421,4426,4432,4433,4434,4436,4437,4438,4441,4448,4453,
	4484,4498,4501,4513,4516,4625,4628,4630,4645,4672,4678,4681,4690,4693,4696,4698,4708,4710,4741,4753,
	4756,4758,4773,5121,5126,5129,5140,5141,5144,5145,5153,5158,5185,5189,5190,5192,5194,5201,5204,5205,
	5206,5209,5218,5221,5224,5252,5257,5264,5268,5269,5272,5273,5274,5281,5284,5285,5289,5378,5381,5386,
	5393,5396,5397,5398,5401,5408,5410,5413,5416,5418,5441,5444,5445,5446,5457,5458,5460,5461,5462,5465,
	5466,5473,5476,5477,5478,5481,5504,5506,5508,5509,5512,5514,5520,5521,5524,5525,5526,5529,5530,5536,
	5538,5541,5633,5636,5637,5638,5653,5654,5656,5658,5665,5670,5696,5698,5700,5701,5704,5706,5713,5717,
	5718,5720,5721,5729,5732,5733,5736,5737,5738,5766,5770,5778,5781,5796,5801,6161,6166,6181,6209,6212,
	6214,6217,6224,6229,6232,6234,6240,6241,6244,6246,6249,6277,6289,6292,6309,6416,6418,6421,6426,6433,
	6437,6466,6468,6469,6472,6481,6484,6485,6486,6489,6490,6496,6501,6506,6537,6545,6546,6549,6552,6561,
	6566,6569,6665,6678,6692,6694,6724,6726,6729,6736,6738,6741,6744,6753,6758,6761,6789,6801,6806,6810,
	8192,8194,8200,8202,8213,8224,8226,8229,8232,8234,8261,8273,8281,8289,8293,8320,8322,8328,8330,8341,
	8352,8354,8357,8360,8362,8453,8465,8468,8473,8485,8514,8516,8521,8533,8536,8538,8545,8548,8549,8550,
	8581,8592,8598,8601,8613,8705,8712,8714,8721,8725,8736,8738,8744,8746,8773,8785,8790,8793,8805,8833,
	8840,8842,8849,8853,8864,8866,8872,8874,9221,9236,9238,9241,9253,9284,9285,9286,9289,9298,9301,9304,
	9306,9318,9349,9361,9364,9369,9377,9381,9481,9493,9505,9513,9536,9541,9544,9553,9556,9557,9561,9570,
	9573,9576,9609,9616,9620,9621,9624,9626,9633,9636,9638,9641,9733,9744,9746,9753,9765,9793,9801,9813,
	9824,9825,9833,9860,9862,9872,9882,10240,10242,10248,10250,10261,10272,10274,10280,10282,10309,10321,10324,10341,
	10368,10370,10376,10378,10400,10402,10408,10410,10505,10513,10516,10521,10533,10566,10569,10578,10581,10593,10596,10598,
	10601,10629,10640,10646,10649,10660,10661,10752,10754,10760,10762,10784,10786,10792,10794,10821,10833,10838,10841,10853,
	10880,10882,10888,10890,10901,10912,10914,10920,10922,16389,16401,16406,16421,16457,16466,16469,16472,16474,16481,16484,
	16486,16532,16537,16545,16550,16640,16641,16644,16646,16649,16658,16661,16662,16664,16666,16673,16678,16681,16709,16712,
	16714,16721,16724,16725,16726,16729,16730,16741,16744,16746,16769,16772,16774,16784,16786,16789,16800,16801,16802,16901,
	16913,16916,16918,16933,16961,16978,16981,16986,16996,17001,17033,17044,17061,17409,17429,17433,17449,17477,17480,17482,
	17489,17492,17493,17494,17505,17506,17509,17512,17514,17537,17542,17545,17552,17554,17557,17568,17569,17577,17665,17666,
	17669,17674,17681,17684,17685,17686,17689,17696,17701,17706,17729,17732,17733,17734,17737,17744,17745,17748,17749,17750,
	17752,17753,17761,17764,17765,17766,17769,17794,17796,17797,17800,17809,17812,17813,17814,17817,17818,17829,17832,17834,
	17921,17925,17929,17940,17941,17944,17946,17953,17956,17961,17984,17986,17989,17992,18000,18001,18002,18005,18006,18009,
	18018,18021,18024,18049,18053,18058,18068,18069,18081,18084,18086,18437,18449,18453,18458,18469,18498,18505,18512,18517,
	18520,18529,18532,18534,18537,18565,18577,18580,18582,18585,18597,18689,18693,18694,18698,18704,18708,18709,18712,18721,
	18724,18726,18752,18757,18762,18769,18770,18772,18773,18774,18777,18784,18786,18789,18790,18794,18822,18825,18834,18837,
	18838,18840,18849,18852,18854,18857,18966,19012,19014,19017,19029,19032,19034,19044,19049,19092,19109,20481,20484,20485,
	20486,20489,20498,20501,20506,20513,20516,20521,20544,20549,20552,20561,20564,20565,20566,20569,20581,20584,20614,20617,
	20629,20632,20640,20641,20646,20649,20741,20744,20745,20746,20753,20756,20757,20758,20760,20761,20768,20773,20774,20776,
	20778,20801,20804,20805,20806,20809,20816,20817,20818,20820,20821,20822,20824,20825,20826,20833,20836,20837,20838,20841,
	20866,20869,20881,20884,20885,20886,20889,20896,20901,20906,20993,20998,21010,21013,21018,21025,21028,21058,21061,21066,
	21073,21076,21077,21078,21081,21090,21093,21125,21136,21138,21141,21145,21146,21156,21508,21509,21521,21524,21525,21526,
	21528,21529,21537,21541,21544,21546,21569,21572,21573,21574,21577,21578,21584,21585,21588,21589,21590,21592,21593,21594,
	21601,21602,21604,21605,21606,21609,21632,21640,21642,21649,21652,21653,21654,21657,21665,21668,21669,21674,21761,21762,
	21764,21765,21766,21769,21776,21777,21778,21780,21781,21782,21785,21786,21793,21796,21797,21798,21801,21824,21825,21826,
	21828,21829,21830,21832,21833,21840,21841,21842,21844,21845,21846,21848,21849,21850,21856,21857,21860,21861,21862,21864,
	21865,21866,21889,21892,21893,21897,21898,21904,21905,21908,21909,21910,21912,21913,21921,21924,21925,21926,21929,22016,
	22017,22018,22020,22022,22024,22025,22033,22036,22037,22040,22041,22048,22049,22050,22052,22053,22054,22056,22057,22081,
	22085,22086,22088,22089,22090,22096,22097,22098,22100,22101,22102,22104,22105,22106,22113,22116,22117,22121,22146,22149,
	22150,22152,22153,22154,22161,22165,22170,22178,22181,22182,22184,22185,22532,22533,22534,22537,22544,22549,22552,22561,
	22570,22597,22600,22602,22609,22612,22613,22614,22616,22617,22624,22626,22628,22629,22658,22665,22672,22674,22677,22680,
	22689,22697,22785,22786,22789,22794,22801,22804,22805,22806,22809,22821,22849,22852,22853,22854,22857,22864,22865,22866,
	22868,22869,22870,22872,22873,22874,22881,22884,22885,22886,22889,22913,22917,22921,22929,22932,22933,22934,22936,22937,
	22949,23044,23048,23061,23066,23072,23077,23078,23081,23109,23112,23113,23121,23125,23126,23128,23129,23138,23141,23144,
	23146,23169,23178,23186,23189,23190,23192,23194,23201,24581,24596,24598,24601,24613,24644,24656,24661,24662,24664,24666,
	24673,24676,24678,24681,24705,24726,24741,24833,24836,24838,24841,24850,24853,24865,24866,24870,24873,24901,24905,24913,
	24917,24918,24921,24933,24934,24938,24964,24970,24978,24981,24993,24998,25001,25105,25110,25113,25152,25153,25158,25173,
	25174,25176,25184,25221,25233,25238,25253,25617,25618,25621,25622,25626,25633,25638,25641,25664,25666,25669,25672,25674,
	25681,25684,25685,25686,25689,25690,25696,25698,25701,25732,25733,25737,25744,25746,25748,25749,25750,25752,25754,25761,
	25764,25769,25861,25864,25866,25873,25877,25878,25881,25924,25925,25926,25929,25936,25937,25940,25941,25942,25945,25953,
	25956,25957,25958,25961,25990,25993,25994,26001,26005,26006,26009,26010,26018,26021,26022,26024,26114,26121,26133,26144,
	26150,26152,26153,26176,26181,26184,26186,26193,26196,26197,26198,26200,26202,26208,26213,26216,26240,26242,26245,26250,
	26260,26262,26264,26265,26272,26276,26278,26282,26646,26649,26661,26689,26706,26709,26714,26721,26729,26757,26769,26776,
	26790,26881,26884,26896,26901,26913,26916,26918,26921,26944,26945,26949,26950,26952,26961,26964,26965,26966,26969,26976,
	26981,26986,27010,27012,27018,27029,27041,27044,27045,27049,27153,27158,27160,27201,27204,27209,27216,27221,27224,27226,
	27236,27237,27241,27270,27284,27288,27290,27302,32768,32770,32776,32778,32800,32802,32808,32810,32837,32848,32849,32852,
	32854,32857,32869,32896,32898,32904,32906,32917,32928,32930,32936,32938,33029,33041,33044,33046,33049,33061,33089,33092,
	33097,33104,33106,33109,33110,33112,33113,33124,33126,33129,33157,33161,33172,33174,33177,33189,33280,33282,33288,33290,
	33301,33312,33314,33320,33322,33361,33364,33369,33381,33408,33410,33416,33418,33429,33440,33442,33448,33450,33812,33817,
	33857,33860,33873,33877,33882,33889,33892,33897,33940,33945,34049,34057,34066,34069,34074,34086,34089,34112,34113,34117,
	34120,34129,34132,34133,34134,34137,34138,34149,34150,34152,34154,34177,34180,34182,34185,34192,34194,34197,34200,34214,
	34321,34326,34329,34341,34369,34372,34377,34378,34384,34389,34393,34394,34401,34406,34410,34437,34449,34458,34468,34816,
	34818,34824,34826,34837,34848,34850,34856,34858,34881,34885,34897,34900,34905,34917,34921,34944,34946,34952,34954,34965,
	34976,34978,34984,34986,35077,35078,35089,35092,35094,35109,35137,35140,35142,35145,35152,35154,35157,35162,35169,35172,
	35205,35222,35225,35237,35328,35330,35336,35338,35349,35360,35362,35368,35370,35397,35409,35412,35414,35456,35458,35464,
	35466,35477,35488,35490,35496,35498,36869,36881,36886,36888,36889,36901,36929,36934,36937,36949,36952,36954,36969,36970,
	36997,37009,37012,37014,37017,37029,37121,37124,37126,37129,37136,37141,37144,37146,37153,37156,37158,37161,37184,37189,
	37200,37201,37204,37205,37206,37209,37218,37221,37252,37254,37266,37269,37272,37281,37284,37286,37289,37381,37393,37396,
	37401,37413,37444,37446,37449,37456,37458,37461,37464,37478,37481,37509,37524,37526,37545,37889,37892,37894,37904,37909,
	37912,37926,37952,37962,37969,37972,37973,37974,37976,37977,37984,37985,37986,37989,38020,38022,38034,38036,38037,38040,
	38049,38057,38144,38149,38152,38154,38160,38161,38164,38165,38166,38169,38177,38181,38185,38186,38209,38212,38213,38214,
	38217,38224,38225,38226,38228,38229,38230,38232,38233,38234,38241,38244,38245,38246,38249,38273,38277,38280,38289,38290,
	38292,38293,38294,38297,38298,38304,38306,38309,38312,38314,38401,38404,38416,38421,38425,38432,38438,38441,38469,38472,
	38473,38481,38482,38485,38486,38489,38501,38504,38530,38532,38537,38538,38546,38548,38549,38564,38566,38569,38917,38934,
	38937,38949,38977,38982,38992,38994,38997,38998,39002,39012,39013,39045,39057,39062,39065,39077,39172,39174,39177,39184,
	39186,39189,39192,39194,39200,39201,39204,39206,39232,39234,39237,39240,39242,39249,39252,39253,39254,39257,39266,39269,
	39270,39274,39297,39300,39312,39314,39317,39322,39329,39334,39429,39445,39461,39492,39494,39497,39504,39509,39512,39521,
	39557,39569,39572,39573,39574,40960,40962,40968,40970,40981,40992,40994,41000,41002,41029,41041,41044,41046,41049,41088,
	41090,41096,41098,41109,41120,41122,41128,41130,41221,41225,41233,41236,41238,41241,41242,41286,41289,41297,41301,41304,
	41306,41313,41316,41349,41360,41362,41366,41369,41474,41480,41482,41488,41497,41506,41512,41514,41541,41553,41558,41561,
	41573,41600,41602,41608,41610,41621,41632,41634,41640,41642,42009,42021,42049,42052,42064,42068,42069,42072,42074,42081,
	42085,42086,42088,42089,42117,42246,42249,42256,42258,42261,42264,42278,42281,42306,42309,42321,42324,42325,42326,42329,
	42341,42346,42369,42372,42373,42374,42377,42386,42389,42392,42501,42513,42518,42522,42529,42533,42564,42566,42570,42578,
	42581,42582,42584,42592,42594,42630,42640,42645,42646,42649,42657,42660,42662,43008,43010,43016,43018,43040,43042,43048,
	43050,43089,43092,43094,43097,43136,43138,43144,43146,43157,43168,43170,43176,43178,43269,43284,43289,43297,43301,43329,
	43344,43349,43354,43361,43366,43369,43408,43414,43520,43522,43528,43530,43552,43554,43560,43562,43601,43604,43606,43648,
	43650,43656,43658,43669,43680,43682,43688,43690,
]
const IQ2_S = UInt16[
	0,2,5,8,10,17,20,22,25,32,34,37,40,65,68,70,73,80,82,85,
	88,97,100,102,105,128,130,133,136,145,148,160,165,170,257,260,262,265,272,274,
	277,280,289,292,320,322,325,328,337,340,342,345,352,357,360,385,388,400,402,405,
	417,420,512,514,517,520,529,532,544,554,577,580,582,585,592,597,640,645,650,660,
	674,1025,1028,1030,1033,1040,1042,1045,1048,1057,1060,1062,1065,1088,1090,1093,1096,1098,1105,1108,
	1110,1113,1120,1122,1125,1153,1156,1158,1161,1168,1173,1176,1185,1188,1280,1282,1285,1288,1290,1297,
	1300,1302,1305,1312,1317,1320,1345,1348,1350,1353,1360,1362,1365,1368,1377,1380,1408,1410,1413,1416,
	1425,1428,1440,1537,1540,1542,1545,1552,1557,1600,1605,1608,1617,1620,1632,1665,1668,1680,2048,2050,
	2053,2056,2065,2068,2070,2073,2080,2085,2090,2113,2116,2118,2121,2128,2130,2133,2136,2145,2148,2176,
	2181,2196,2218,2305,2308,2320,2322,2325,2328,2337,2368,2373,2376,2385,2388,2400,2433,2448,2560,2577,
	2580,2594,2600,2602,2640,2713,4097,4100,4102,4105,4112,4114,4117,4120,4129,4132,4134,4160,4162,4165,
	4168,4177,4180,4182,4185,4192,4194,4197,4200,4225,4228,4230,4240,4245,4248,4257,4260,4352,4354,4357,
	4360,4362,4369,4372,4374,4377,4384,4386,4389,4392,4417,4420,4422,4425,4432,4434,4437,4440,4449,4452,
	4480,4482,4485,4488,4497,4500,4609,4612,4617,4624,4629,4641,4644,4672,4677,4689,4692,4737,4740,4752,
	5120,5122,5125,5128,5137,5140,5142,5145,5152,5157,5160,5185,5188,5190,5193,5200,5202,5205,5208,5217,
	5220,5248,5250,5253,5256,5265,5268,5280,5377,5380,5382,5385,5392,5394,5397,5400,5409,5412,5440,5442,
	5445,5448,5457,5460,5472,5505,5508,5520,5632,5637,5640,5649,5652,5664,5697,5700,5712,5760,5802,6145,
	6148,6150,6153,6160,6165,6168,6177,6208,6210,6213,6216,6225,6228,6240,6273,6276,6400,6402,6405,6408,
	6417,6420,6432,6465,6468,6480,6505,6562,6660,6672,6720,6742,8192,8194,8197,8200,8209,8212,8214,8217,
	8224,8229,8234,8257,8260,8272,8274,8277,8292,8320,8330,8340,8362,8449,8452,8464,8466,8469,8481,8512,
	8514,8517,8529,8532,8544,8577,8580,8592,8704,8714,8738,8744,8746,8772,8784,8840,8842,8872,9217,9220,
	9222,9225,9232,9237,9240,9249,9252,9280,9282,9285,9288,9297,9300,9312,9345,9348,9360,9472,9477,9480,
	9489,9492,9504,9537,9540,9552,9574,9600,9729,9732,9744,9792,9817,10240,10245,10257,10260,10305,10308,10320,
	10378,10410,10497,10500,10512,10645,10762,10786,10852,10888,10890,16385,16388,16390,16393,16400,16402,16405,16408,16410,
	16417,16420,16422,16448,16450,16453,16456,16458,16465,16468,16470,16473,16480,16482,16485,16513,16516,16528,16533,16536,
	16545,16548,16640,16642,16645,16648,16657,16660,16662,16665,16672,16674,16677,16705,16708,16710,16713,16720,16722,16725,
	16728,16737,16740,16768,16770,16773,16776,16785,16788,16800,16897,16900,16912,16914,16917,16920,16932,16960,16965,16968,
	16977,16980,16992,17025,17028,17408,17410,17413,17416,17418,17425,17428,17430,17433,17440,17442,17445,17448,17473,17476,
	17478,17481,17488,17490,17493,17496,17505,17508,17536,17538,17541,17544,17553,17556,17568,17665,17668,17670,17673,17680,
	17682,17685,17688,17697,17700,17728,17730,17733,17736,17745,17748,17760,17770,17793,17796,17808,17920,17922,17925,17928,
	17937,17940,17952,17985,17988,18000,18048,18085,18433,18436,18441,18448,18450,18453,18456,18465,18468,18496,18498,18501,
	18504,18513,18516,18528,18564,18576,18688,18690,18693,18696,18705,18708,18720,18753,18756,18768,18816,18838,18945,18948,
	18960,19008,20480,20482,20485,20488,20497,20500,20502,20505,20512,20514,20517,20520,20545,20548,20550,20553,20560,20562,
	20565,20568,20577,20580,20608,20610,20613,20616,20625,20628,20737,20740,20742,20745,20752,20754,20757,20760,20769,20772,
	20800,20802,20805,20808,20817,20820,20832,20865,20868,20880,20992,20997,21000,21009,21012,21024,21057,21060,21072,21097,
	21120,21505,21508,21510,21513,21520,21522,21525,21528,21537,21540,21568,21570,21573,21576,21585,21588,21600,21633,21636,
	21648,21760,21762,21765,21768,21777,21780,21792,21825,21828,21840,21888,22017,22020,22032,22054,22080,22528,22530,22533,
	22536,22545,22548,22560,22593,22596,22608,22618,22656,22785,22788,22800,22848,23040,23065,23173,23208,24577,24580,24582,
	24592,24594,24597,24600,24609,24612,24640,24645,24648,24657,24660,24672,24708,24720,24832,24834,24837,24840,24849,24852,
	24864,24897,24900,24912,24960,24985,25092,25104,25152,25174,25249,25600,25605,25608,25617,25620,25632,25665,25668,25680,
	25728,25857,25860,25872,25920,25930,25960,26002,26112,26260,26625,26628,26640,26725,26776,26880,26922,27202,27297,32768,
	32770,32773,32776,32785,32788,32793,32800,32805,32833,32836,32848,32850,32853,32856,32865,32896,32901,32913,32916,33025,
	33028,33033,33040,33042,33045,33048,33057,33060,33088,33090,33093,33096,33105,33108,33153,33156,33168,33193,33280,33285,
	33290,33297,33300,33345,33348,33360,33793,33796,33798,33801,33808,33810,33813,33816,33825,33856,33858,33861,33864,33873,
	33876,33888,33921,33924,33936,34048,34050,34053,34056,34065,34068,34080,34113,34116,34128,34176,34186,34305,34308,34320,
	34345,34368,34816,34821,34833,34836,34881,34884,34896,34978,35073,35076,35136,35173,35362,35416,35418,35458,35490,36865,
	36868,36873,36880,36882,36885,36888,36900,36928,36930,36933,36936,36945,36948,36960,36993,36996,37008,37120,37125,37137,
	37140,37185,37188,37200,37210,37377,37380,37392,37440,37542,37888,37890,37893,37896,37905,37908,37920,37953,37956,37968,
	38016,38038,38145,38148,38160,38208,38296,38305,38400,38470,38500,38913,38916,38928,38950,38976,39081,39168,39241,39250,
	39568,40960,40965,40970,40980,40994,41002,41025,41028,41040,41122,41130,41280,41317,41474,41482,41506,41512,41514,41602,
	41608,41610,41640,41985,41988,42000,42048,42121,42148,42240,42265,42577,43018,43048,43170,43348,43398,43528,43530,43552,
	43554,43560,43656,43690,
]
const IQ4 = Int8[-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]
const NF4 = [-1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453, -0.28444138169288635, -0.18477343022823334,
	-0.09105003625154495, 0.0, 0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224,
	0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0]
ky(v, b) = foldl((a, l) -> a | (v[l+1] % UInt16) << (b * l), 0:length(v)-1; init=0x0000)
"iq1/iq2/iq3_nearest over grid g with n lanes of b bits: exact key → its first index; else the candidates within the first sh
distance shells in (distance, index) order, best by e(1-based index) (first minimum). Writes the lanes to lv; 0-based index."
function near(g, b, n, sh, lv, e)
	r(p, l) = Int(p >> (b * l) & (1 << b - 1))
	i = findfirst(==(ky(lv, b)), g)
	if i === nothing
		d = sort!([(sum(l -> (r(g[j], l) - lv[l+1])^2, 0:n-1), j) for j in eachindex(g)]); u = unique(first.(d))
		h = length(u) >= sh ? u[sh] : u[1]; i = fm(e, [j for (x, j) in d if x <= h])
	end
	for l in 0:n-1; lv[l+1] = r(g[i], l) end
	i - 1
end
nq(g, b, sh, lv, x, w, s) = (n = b == 3 ? 4 : 8; near(g, b, n, sh, lv, j -> sm(l -> (d = s * F(2 * (g[j] >> (b * l) & (1 << b - 1)) + 1) - x[l+1]; w[l+1] * d * d), 0:n-1)))
n1(lv, x, w, s, t) = near(IQ1, 2, 8, 3, lv, j -> sm(l -> (d = s * (F(IQ1[j] >> 2l & 3) - 1 + 0.125f0 * F(t)) - x[l+1]; w[l+1] * d * d), 0:7))
sh1(md, p, g) = ((!md && p == 0) || (md && (g == 0 ? p < 2 : p % 2 == 0))) ? 1 : -1
"Magnitudes and 8-lane sign bytes; with par an odd sign count flips the lane of least w·x² and keeps 7 bits."
function sgn(x, w, ng, par)
	m = abs.(x); s = zeros(UInt8, ng)
	for g in 0:ng-1
		n = 0; for l in 0:7; x[8g+l+1] < 0 && (n += 1; s[g+1] |= 0x01 << l) end
		if par && isodd(n)
			l = fm(a -> w[8g+a+1] * x[8g+a+1] * x[8g+a+1], 0:7); m[8g+l+1] = -m[8g+l+1]; s[g+1] ⊻= 0x01 << l
		end
		par && (s[g+1] &= 0x7f)
	end
	m, s
end
"Levels ← clamp(qround((iv·m − 1)/2)) then grid-snap each lane group at scale s, skipping groups in sk; returns on-grid flags."
function snap!(L, g, b, sh, iv, s, m, rw, sk=falses(8))
	n = b == 3 ? 4 : 8; on = trues(length(L) ÷ n)
	for k in 0:length(L)÷n-1
		sk[k+1] && continue
		r = n*k+1:n*k+n
		for i in r; L[i] = i8(cl(qr(0.5f0 * (iv * m[i] - 1)), 0, b == 3 ? 7 : 2)) end
		on[k+1] = ky(view(L, r), b) in g; nq(g, b, sh, view(L, r), view(m, r), view(rw, r), s)
	end
	on
end
qq(L, w, m) = (qx = q2 = 0f0; for i in eachindex(L); y = F(2L[i] + 1); qx += w[i] * m[i] * y; q2 += w[i] * y * y end; (qx, q2))
pad(V, p, k) = [get(V, p + i, 0f0) for i in 1:k]
sc4(s, sc, t) = cl(qr(0.5f0 * (s / sc - 1)), 0, t)

function qps(x, w, nm)
	M = foldl(fmax, x; init=0f0); M < 1f-15 && return 0f0
	N = F(nm); iv = N / M
	er(v) = sm(i -> (d = x[i] - fmin(qr(v * x[i]), N) / v; w[i] * d * d), eachindex(x))
	be = er(iv)
	for s in -4:4
		s == 0 && continue
		t = (N + 0.1f0 * F(s)) / M; e = er(t); e < be && (be = e; iv = t)
	end
	L = zeros(Int8, length(x)); qx = q2 = 0f0
	for i in eachindex(x); L[i] = i8(fmin(qr(iv * x[i]), N)); qx += w[i] * x[i] * F(L[i]); q2 += w[i] * F(L[i]) * F(L[i]) end
	for _ in 1:5
		ch = false
		for i in eachindex(x)
			y = F(L[i]); a = qx - w[i] * x[i] * y; q = q2 - w[i] * y * y
			if a > 0 && q > 0
				z = i8(fmin(qr(x[i] * q / a), N))
				if z != L[i]
					u = a + w[i] * x[i] * F(z); v = q + w[i] * F(z) * F(z)
					u * u * q2 > qx * qx * v && (L[i] = z; qx = u; q2 = v; ch = true)
				end
			end
		end
		ch || break
	end
	q2 > 0 ? qx / q2 : 0f0
end
function iq1(V, I, md)
	o = UInt8[]; z = md ? 16 : 32; nb = 256 ÷ z
	for p in 0:256:length(V)-1
		X = pad(V, p, 256); Im = pad(I, p, 256); s2 = 2f0 * sm(i -> X[i] * X[i], 1:256) / 256f0
		P = zeros(UInt8, md ? 56 : 48); S = zeros(F, nb); T = zeros(Int8, nb); mx = 0f0
		for b in 0:nb-1
			x = X[b*z+1:b*z+z]; w = [Im[b*z+i] * sqrt(s2 + x[i] * x[i]) for i in 1:z]; lv = ones(Int8, z)
			M = foldl(fmax, abs.(x); init=0f0); M < (md ? 1f-7 : 1f-12) && continue
			q = sortperm(x; by=tk, alg=MergeSort); sx = zeros(F, z + 1); sw = zeros(F, z + 1)
			for j in 1:z; sx[j+1] = sx[j] + w[q[j]] * x[q[j]]; sw[j+1] = sw[j] + w[q[j]] end
			be, sc, sp, pt = -Inf32, M, (0, 0), -1
			for f1 in 0:z, f2 in f1:z, c in (md ? (0, 1, 2, 3) : (0, 3))
				if md
					qx = q2 = 0f0
					for j in 1:z
						l = q[j]; y = F(j <= f1 ? 0 : j <= f2 ? 1 : 2) - 1 + 0.125f0 * F(sh1(true, c, (l - 1) ÷ 8)); qx += w[l] * y * x[l]; q2 += w[l] * y * y
					end
				else
					t = 0.125f0 * F(sh1(false, c, 0)); a = (-1f0 + t, t, 1f0 + t); A = (sx[f1+1] - sx[1], sx[f2+1] - sx[f1+1], sx[z+1] - sx[f2+1])
					B = (sw[f1+1] - sw[1], sw[f2+1] - sw[f1+1], sw[z+1] - sw[f2+1])
					qx = A[1] * a[1] + A[2] * a[2] + A[3] * a[3]; q2 = B[1] * a[1] * a[1] + B[2] * a[2] * a[2] + B[3] * a[3] * a[3]
				end
				q2 > 0 && qx * qx > be * q2 && (sc = qx / q2; be = sc * qx; sp = (f1, f2); pt = c)
			end
			pt < 0 && continue
			for j in 1:z; lv[q[j]] = j <= sp[1] ? 0 : j <= sp[2] ? 1 : 2 end
			sc < 0 && (lv .= 2 .- lv; sc = -sc; pt = 3 - pt)
			ix = zeros(Int, z ÷ 8); chg = false
			for g in 0:z÷8-1
				r = 8g+1:8g+8; chg |= ky(view(lv, r), 2) ∉ IQ1
				ix[g+1] = n1(view(lv, r), view(x, r), view(w, r), sc, sh1(md, pt, g))
			end
			if chg
				qx = q2 = 0f0
				for l in 1:z; y = F(lv[l]) - 1 + 0.125f0 * F(sh1(md, pt, (l - 1) ÷ 8)); qx += w[l] * y * x[l]; q2 += w[l] * y * y end
				qx > 0 && q2 > 0 && (sc = qx / q2)
			end
			if md
				P[2b+1] = ix[1] % UInt8; P[2b+2] = ix[2] % UInt8; P[33+b] = (ix[1] >> 8) % UInt8 | ((ix[2] >> 8) % UInt8) << 4 | (0x00, 0x80, 0x08, 0x88)[pt+1]
			else
				h = 0x0000; for g in 0:3; P[4b+g+1] = ix[g+1] % UInt8; h |= UInt16(ix[g+1] >> 8) << 3g end; w16!(P, 32 + 2b, h)
			end
			S[b+1] = sc; T[b+1] = pt; mx = fmax(mx, sc)
		end
		mx == 0 && (md || put_half(o, 0f0); append!(o, P); continue)
		sc = mx / 15f0
		if md
			qx = q2 = 0f0
			for b in 0:15
				c = rs(UInt16, sc4(S[b+1], sc, 7)); w16!(P, 48 + 2(b ÷ 4), r16(P, 48 + 2(b ÷ 4)) | c << (3 * (b % 4)))
				for l in 0:15
					g = l ÷ 8; gi = Int(P[2b+g+1]) | Int(P[33+b] >> 4g & 7) << 8
					y = (F(IQ1[gi+1] >> 2(l % 8) & 3) - 1 + 0.125f0 * F(sh1(true, T[b+1], g))) * F(2c + 1)
					xv = X[16b+l+1]; wt = Im[16b+l+1] * sqrt(s2 + xv * xv); qx += wt * y * xv; q2 += wt * y * y
				end
			end
			q2 > 0 && (sc = qx / q2); bt = fp16(sc * 1.1125f0)
			for k in 0:3; w16!(P, 48 + 2k, r16(P, 48 + 2k) | (bt >> 4k & 15) << 12) end
		else
			for b in 0:7; w16!(P, 32 + 2b, r16(P, 32 + 2b) | (rs(UInt16, sc4(S[b+1], sc, 7)) | UInt16(T[b+1] != 0) << 3) << 12) end
			put_half(o, sc * 1.125f0)
		end
		append!(o, P)
	end
	o
end
"iq2_xxs (x = true, IQ2_XXS) and iq2_16 (xs: IQ2_XS with importance, else IQ2_S)."
function iq2(V, I, x2, xs)
	g = x2 ? IQ2_XXS : xs ? IQ2_XS : IQ2_S; sh = xs || x2 ? 2 : 1; o = UInt8[]; z = x2 ? 32 : 16; nb = 256 ÷ z
	for p in 0:256:length(V)-1
		X = pad(V, p, 256); Im = I === nothing ? zeros(F, 256) : pad(I, p, 256)
		s2 = (xs || x2 ? 1f0 : 2f0) * sm(i -> X[i] * X[i], 1:256) / 256f0
		P = zeros(UInt8, x2 ? 64 : xs ? 72 : 80); S = zeros(F, nb); mx = 0f0
		for b in 0:nb-1
			x = X[z*b+1:z*b+z]; w = [xs || x2 ? Im[z*b+i] * sqrt(s2 + x[i] * x[i]) : 0.25f0 * s2 + x[i] * x[i] for i in 1:z]
			m, sg = sgn(x, w, z ÷ 8, xs || x2); M = foldl(fmax, m; init=0f0); rw = sqrt.(w); L = zeros(Int8, z); on = trues(2)
			M < (xs || x2 ? 1f-15 : 1f-8) && continue
			if x2
				sd = qps(m, w, 4); ef = sd * 3f0; ef <= 0 && continue
				be = 0f0; sc = sd; st = -6:6
			else
				be = 0f0; sc = M / 5f0; ef = M; st = -9:9
			end
			for s in st
				iv = (5f0 + 0.1f0 * F(s)) / ef; t = zeros(Int8, z); to = snap!(t, g, 2, sh, iv, 1 / iv, m, rw)
				qx, q2 = qq(t, w, m); q2 > 0 && qx * qx > be * q2 && (sc = qx / q2; be = sc * qx; L = t; on = to)
			end
			if (x2 || !all(on)) && sc > 0
				snap!(L, g, 2, sh, 1 / sc, sc, m, rw, x2 ? falses(8) : on); qx, q2 = qq(L, w, m); q2 > 0 && (sc = qx / q2)
			end
			sc < 0 && (sc = -sc; sg .= xs || x2 ? .~sg .& 0x7f : .~sg)
			for k in 0:z÷8-1
				r = 8k+1:8k+8; i = nq(g, 2, sh, view(L, r), view(m, r), view(rw, r), sc); y = 2b + k
				x2 ? (P[8b+k+1] = i % UInt8) : xs ? w16!(P, 2y, UInt16(i) | UInt16(sg[k+1]) << 9) :
					(P[y+1] = i % UInt8; P[65+y÷4] |= UInt8(i >> 8) << 2(y % 4); P[33+y] = sg[k+1])
			end
			x2 && w32!(P, 8b + 4, UInt32(sg[1]) | UInt32(sg[2]) << 7 | UInt32(sg[3]) << 14 | UInt32(sg[4]) << 21)
			S[b+1] = sc; mx = fmax(mx, sc)
		end
		mx == 0 && (put_half(o, 0f0); append!(o, P); continue)
		sc = mx / 31f0
		for b in 0:nb-1
			c = u8(sc4(S[b+1], sc, 15))
			x2 ? w32!(P, 8b + 4, r32(P, 8b + 4) | UInt32(c) << 28) : (P[(xs ? 64 : 72)+b÷2+1] |= c << (b % 2 * 4))
		end
		put_half(o, sc * (xs || x2 ? 1f0 : 0.9875f0)); append!(o, P)
	end
	o
end
"iq3_xxs and (s3) iq3_s."
function iq3(V, s3)
	g = s3 ? IQ3_S : IQ3_XXS; o = UInt8[]
	for p in 0:256:length(V)-1
		X = pad(V, p, 256); P = zeros(UInt8, s3 ? 108 : 96); S = zeros(F, 8); mx = 0f0
		for b in 0:7
			x = X[32b+1:32b+32]; w = x .* x; m, sg = s3 ? (abs.(x), UInt8[]) : sgn(x, w, 4, true)
			M = foldl(fmax, m; init=0f0); (s3 ? M == 0 : M < 1f-6) && continue
			rw = sqrt.(w); be = 0f0; sc = M / 15f0; L = zeros(Int8, 32)
			for s in (s3 ? (-9:9) : (-15:15))
				iv = (15f0 + 0.2f0 * F(s)) / M; t = zeros(Int8, 32); snap!(t, g, 3, 2, iv, 1 / iv, m, rw)
				qx, q2 = qq(t, w, m); q2 > 0 && qx * qx > be * q2 && (sc = qx / q2; be = sc * qx; L = t)
			end
			for k in 0:7
				r = 4k+1:4k+4; i = nq(g, 3, 2, view(L, r), view(m, r), view(rw, r), sc); P[8b+k+1] = i % UInt8
				s3 && (P[65+b] |= UInt8(i >> 8) << k)
			end
			if s3
				for k in 0:3; P[73+4b+k] = foldl((a, l) -> a | UInt8(x[8k+l+1] < 0) << l, 0:7; init=0x00) end
			else
				w32!(P, 64 + 4b, UInt32(sg[1]) | UInt32(sg[2]) << 7 | UInt32(sg[3]) << 14 | UInt32(sg[4]) << 21)
			end
			S[b+1] = sc; mx = fmax(mx, sc)
		end
		mx == 0 && (put_half(o, 0f0); append!(o, P); continue)
		sc = mx / 31f0; c(b) = u8(sc4(S[b+1], sc, 15))
		if s3
			for k in 0:3; P[105+k] = c(2k) | c(2k + 1) << 4 end
		else
			for b in 0:7; w32!(P, 64 + 4b, r32(P, 64 + 4b) | UInt32(c(b)) << 28) end
		end
		put_half(o, sc * (s3 ? 1.033f0 : 1.0125f0)); append!(o, P)
	end
	o
end
i4c(v) = UInt8(fm(i -> abs(v - F(IQ4[i])), 1:16) - 1)
function i4f(x, n)
	e = 0f0; for v in x; abs(v) > abs(e) && (e = v) end
	abs(e) < 1f-15 && return 0f0, zeros(UInt8, length(x))
	a = n > 0 ? -e / F(IQ4[1]) : e / F(IQ4[1])
	f(iv) = foldl((s, v) -> (y = F(IQ4[i4c(v * iv)+1]); (s[1] + v * v * y * v, s[2] + v * v * y * y)), x; init=(0f0, 0f0))
	u, d = f(1 / a); sc = d > 0 ? u / d : 0f0; be = sc * u
	for t in -n:n
		u, d = f((F(t) + F(IQ4[1])) / e); d > 0 && u * u > be * d && (sc = u / d; be = sc * u)
	end
	iv = n > 0 && sc != 0 ? 1 / sc : 1 / a
	sc, [i4c(v * iv) for v in x]
end

# ---- StorageFormat (Rust QUANTIZATIONS, StorageCodec, StorageSpec, impl StorageFormat, impl Integer) ----
Q(c, a, b, v, k, s, n, f, x...) = (codec=c, family=a, bits=b, variants=v, block=k, stride=s, name=n, native=(f=f, a=x))
SL(b, v) = QIR.ScalarLayout(1, 5, b, v)
I4(e, x) = QIR.Iq4Layout(1, e, 4, x, "iq4", IQ4)
IL(m, p, n, t) = QIR.IqLayout(m, 4, 1, p, n, t)
I1(m) = QIR.Iq1Layout(2, 3, 1, m, "iq1", IQ1)
const KV = (3, 4, 5, 6)
const QS = (Q(:Q4_0, 0, 4, (0,), 32, 18, "q4_0", dequant_scalar, SL(4, 0)), Q(:Q4_1, 0, 4, (1,), 32, 20, "q4_1", dequant_scalar, SL(4, 1)),
	Q(:Q5_0, 0, 5, (0,), 32, 22, "q5_0", dequant_scalar, SL(5, 0)), Q(:Q5_1, 0, 5, (1,), 32, 24, "q5_1", dequant_scalar, SL(5, 1)),
	Q(:Q8_0, 0, 8, (0,), 32, 34, "q8_0", dequant_scalar, SL(8, 0)), Q(:Q8_1, 0, 8, (1,), 32, 36, "q8_1", dequant_scalar, SL(8, 1)),
	Q(:NF4, 0, 4, (2,), 0, 0, "q4_nf", nothing), Q(:Q2K, 0, 2, (3,), 256, 84, "q2k", dequant_q2k), Q(:Q3K, 0, 3, KV, 256, 110, "q3k", dequant_q3k),
	Q(:Q4K, 0, 4, KV, 256, 144, "q4k", dequant_q45k, 4), Q(:Q5K, 0, 5, KV, 256, 176, "q5k", dequant_q45k, 5), Q(:Q6K, 0, 6, KV, 256, 210, "q6k", dequant_q6k),
	Q(:Q8K, 0, 8, (3,), 256, 292, "q8k", dequant_q8k), Q(:IQ4NL, 1, 4, (5,), 32, 18, "iq4nl", dequant_iq4, I4(1, false)),
	Q(:IQ4XS, 1, 4, (2,), 256, 136, "iq4xs", dequant_iq4, I4(6, true)), Q(:IQ3XXS, 1, 3, (1,), 256, 98, "iq3xxs", dequant_iq, IL(3, :Xxs, "iq3xxs", IQ3_XXS)),
	Q(:IQ2XXS, 1, 2, (1,), 256, 66, "iq2xxs", dequant_iq, IL(2, :Xxs, "iq2xxs", IQ2_XXS)), Q(:IQ2XS, 1, 2, (2,), 256, 74, "iq2xs", dequant_iq, IL(2, :Xs, "iq2xs", IQ2_XS)),
	Q(:IQ2S, 1, 2, (3,), 256, 82, "iq2s", dequant_iq, IL(2, :S, "iq2s", IQ2_S)), Q(:IQ1S, 1, 1, (3,), 256, 50, "iq1s", dequant_iq1, I1(false)),
	Q(:IQ1M, 1, 1, (4,), 256, 56, "iq1m", dequant_iq1, I1(true)), Q(:IQ3S, 1, 3, (3,), 256, 110, "iq3s", dequant_iq, IL(3, :S, "iq3s", IQ3_S)))
quant(c) = QS[findfirst(r -> r.codec == c, QS)]
decode(n, o) = n.f === nothing ? panic("internal error: entered unreachable code: NF4 dequantization requires its model codebook") : n.f(o, n.a...)
function qtable(n)
	(isempty(n.a) || !hasproperty(n.a[1], :table)) && return nothing
	t = n.a[1]; y = eltype(t.table) == Int8 ? "i8" : "i16"
	(name=t.table_name, def="@recipe_model_$(t.table_name) = private unnamed_addr constant [$(length(t.table)) x $y] [$(join(("$y $v" for v in t.table), ", "))]\n")
end
fv(f) = (f.code >> 12, f.code % UInt8, f.code >> 8 & 15)
Recipe.spec(f::StorageFormat) = ((a, b, v) = fv(f); i = findfirst(r -> r.family == a && r.bits == b && v in r.variants, QS);
	i === nothing ? nothing : (codec=QS[i].codec, block=QS[i].block, stride=QS[i].stride))
Recipe.valid(f::StorageFormat) = spec(f) !== nothing || selection(f) !== nothing
Recipe.unavailable(f::StorageFormat) = RecipeError("$(quantization(f.code)) is unavailable; available GGML formats: Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q8_1, Q2_K, Q3_K, Q3_K_S, Q3_K_M, Q3_K_L, Q4_K, Q4_K_S, Q4_K_M, Q5_K, Q5_K_S, Q5_K_M, Q6_K, Q8_K, Q4_NF, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ2_M, IQ3_XXS, IQ3_XS, IQ3_S, IQ3_M, IQ4_XS, and IQ4_NL")
Recipe.selection(f::StorageFormat) = ((a, b, v) = fv(f); a == 0 && (b in (3, 4, 5) && v in (4, 5) || b == 3 && v == 6) || a == 1 && (b == 2 && v == 4 || b == 3 && v in (2, 4)) ? v : nothing)
function Recipe.tensor(f::StorageFormat, ro, mo, out)
	a, b, _ = fv(f); s = selection(f); s === nothing && panic("called `Option::unwrap()` on a `None` value")
	out && return 0x0306
	a == 1 && return b == 2 && s == 4 && (ro in (2, 3) || mo) ? 0x1303 : b == 3 && s == 2 && (ro in (0, 1) || !mo) ? 0x1103 :
		b == 3 && s == 4 && (ro in (2, 3) || mo) ? 0x0304 : 0x1300 | b
	0x0300 | UInt16(b == 2 && ro in (2, 3) ? 3 : b == 3 && s == 5 && ro == 2 ? 5 : b == 3 && s == 5 && ro == 3 ? 4 : b == 3 && s == 6 && ro in (2, 3) ? 5 :
		b == 4 && s == 4 && ro == 2 ? 5 : b in (4, 5) && s == 5 && ro == 2 && mo ? 6 : b)
end
Recipe.encode(f::StorageFormat, A, I, c::Config) = ((b, k) = compress(f, A, I, c); StoredWeight(f, length(A), b, k, collect(Float64, A)))
function Recipe.nf4_codebook(cb, n, nb)
	v = isempty(cb) ? 0.0 : Float64(cb[1])
	require(isfinite(v) && v - trunc(v) == 0 && v >= 1 && v <= 1.8446744073709552e19, "NF4 block size is invalid")
	k = rs(Int, v); require(length(cb) == 17 + cld(n, k) && nb == cld(n, 2), "NF4 weights are invalid")
	k, view(cb, 2:17), view(cb, 18:length(cb))
end
function Recipe.decompress(f::StorageFormat, d, cb, n)
	s = spec(f); s === nothing && throw(unavailable(f)); r = quant(s.codec); H = Recipe.QIR.HostQuantOps
	if r.native.f === nothing
		k, t, c = nf4_codebook(cb, n, length(d)); return [Float64(dequant_nf4(H(d, i), k, "nf4", t, "nf4_scales", c)) for i in 0:n-1]
	end
	require(length(d) >= cld(n, r.block) * r.stride, "GGML quantized weights are invalid"); o = Float64[]
	for p in 0:r.stride:length(d)-r.stride
		append!(o, [Float64(decode(r.native, H(view(d, p+1:p+r.stride), i))) for i in 0:min(r.block, n - length(o))-1])
	end
	o
end
"Integer::compress → (bytes, codebook)."
function compress(f::StorageFormat, A, I, cf)
	s = spec(f); s === nothing && throw(unavailable(f)); q = s.codec; r = quant(q); B = r.bits; n = length(A); V = F.(A); o = UInt8[]
	ch(k) = (pad(V, p, k) for p in 0:k:n-1)
	if r.family == 0 && r.block == 32
		vr = r.variants[1]; T = F((1 << B) - 1)
		for x in ch(32)
			lo = foldl(fmin, x; init=Inf32); hi = foldl(fmax, x; init=-Inf32); ex = x[lm(i -> abs(x[i]), 1:32)]
			sc = B == 8 ? abs(ex) / 127f0 : vr == 0 ? ex / F(-(1 << (B - 1))) : (hi - lo) / T; iv = sc == 0 ? 0f0 : 1 / sc
			put_half(o, sc); vr == 1 && B != 8 && put_half(o, lo)
			lw = zeros(UInt8, 32); hg = zeros(UInt8, 4); t8 = 0
			for i in 0:31
				v = x[i+1]; c = u8(cl(B == 8 ? rround(v * iv) + 128f0 : vr == 0 ? v * iv + F(1 << (B - 1)) + 0.5f0 : (v - lo) * iv + 0.5f0, 0, T))
				B in (4, 5) && (lw[i%16+1] |= (c & 0x0f) << (i ÷ 16 * 4)); B == 5 && (hg[i÷8+1] |= (c >> 4) << (i % 8))
				B == 8 && (lw[i+1] = c - 0x80; t8 += reinterpret(Int8, lw[i+1]))
			end
			B == 5 && append!(o, hg); B == 8 && vr == 1 && put_half(o, sc * F(t8)); append!(o, lw[1:(B == 8 ? 32 : 16)])
		end
	elseif q == :Q2K
		for x in ch(256)
			cd = zeros(UInt8, 256); bs = zeros(F, 16); mn = zeros(F, 16)
			for b in 0:15; r = 16b+1:16b+16; bs[b+1], mn[b+1] = qkx2(view(x, r), abs.(x[r]), 3, (-0.5f0, 0.1f0, 15), true, view(cd, r)) end
			ms, mm = pmax(bs), pmax(mn); d0, m0 = ms / 15f0, mm / 15f0; sd, sn = unfp16(fp16(d0)), unfp16(fp16(m0)); ps = zeros(UInt8, 16)
			for b in 0:15
				a = ms > 0 ? u8(qr(15f0 * bs[b+1] / ms)) : 0x00; c = mm > 0 ? u8(qr(15f0 * mn[b+1] / mm)) : 0x00
				ps[b+1] = a | c << 4; d = sd * F(a); m = sn * F(c)
				if d != 0; for i in 16b+1:16b+16; cd[i] = u8(cl(qr((x[i] + m) / d), 0, 3)) end end
			end
			pk = zeros(UInt8, 64)
			for g in 0:128:255, i in 0:31; pk[g÷4+i+1] = cd[g+i+1] | cd[g+i+33] << 2 | cd[g+i+65] << 4 | cd[g+i+97] << 6 end
			append!(o, ps, pk); put_half(o, d0); put_half(o, m0)
		end
	elseif q in (:Q3K, :Q6K)
		k6 = q == :Q6K
		for x in ch(256)
			cd = zeros(Int8, 256); bs = zeros(F, 16); mx = ex = 0f0
			for b in 0:15
				r = 16b+1:16b+16; bs[b+1] = k6 ? qxl(view(x, r), 32, view(cd, r)) : q3(view(x, r), view(cd, r))
				abs(bs[b+1]) > ex && (ex = abs(bs[b+1]); mx = bs[b+1])
			end
			iv = k6 ? (ex < 1f-15 ? 0f0 : -128f0 / mx) : mx == 0 ? 0f0 : -32f0 / mx; d0 = iv == 0 ? 0f0 : 1 / iv; sd = unfp16(fp16(d0))
			S = zeros(UInt8, k6 ? 16 : 12)
			for b in 0:15
				if k6
					S[b+1] = i8(fmin(qr(iv * bs[b+1]), 127f0)) % UInt8; sv = reinterpret(Int8, S[b+1])
				else
					c = i8(cl(qr(iv * bs[b+1]), -32, 31)) + Int8(32); j = b < 8 ? b + 1 : b - 7; h = b < 8 ? 0 : 4
					S[j] |= ((c % UInt8) & 0x0f) << h; S[b%4+9] |= ((c >> 4) % UInt8) << (2 * (b ÷ 4))
					sv = (((S[j] >> h) & 0x0f) | ((S[9+b%4] >> (2 * (b ÷ 4))) & 0x03) << 4) % Int8 - Int8(32)
				end
				d = sd * F(sv); L = k6 ? 32 : 4
				if d != 0; for i in 16b+1:16b+16; cd[i] = i8(cl(qr(x[i] / d), -L, L - 1)) + Int8(L) end end
			end
			if k6
				lw = zeros(UInt8, 128); hg = zeros(UInt8, 64)
				for g in 0:128:255, i in 0:31
					c = [cd[g+i+1+32k] % UInt8 for k in 0:3]
					lw[g÷2+i+1] = (c[1] & 0x0f) | (c[3] & 0x0f) << 4; lw[g÷2+i+33] = (c[2] & 0x0f) | (c[4] & 0x0f) << 4
					hg[g÷4+i+1] = c[1] >> 4 | (c[2] >> 4) << 2 | (c[3] >> 4) << 4 | (c[4] >> 4) << 6
				end
				append!(o, lw, hg, S)
			else
				hg = zeros(UInt8, 32); lw = zeros(UInt8, 64)
				for i in 0:255
					c = cd[i+1] % UInt8; c > 3 && (hg[i%32+1] |= 0x01 << (i ÷ 32); c -= 0x04)
					lw[i÷128*32+i%32+1] |= c << (i % 128 ÷ 32 * 2)
				end
				append!(o, hg, lw, S)
			end
			put_half(o, d0)
		end
	elseif q in (:Q4K, :Q5K)
		L = B == 4 ? 15 : 31
		for x in ch(256)
			cd = zeros(UInt8, 256); bs = zeros(F, 8); mn = zeros(F, 8)
			for b in 0:7
				r = 32b+1:32b+32; sl = view(x, r); rm = sqrt(sm(v -> v * v, sl) / 32f0)
				bs[b+1], mn[b+1] = qkx2(sl, rm .+ abs.(sl), L, B == 4 ? (-1f0, 0.1f0, 20) : (-0.5f0, 0.1f0, 15), false, view(cd, r))
			end
			ms, mm = pmax(bs), pmax(mn); d0, m0 = ms / 63f0, mm / 63f0; sd, sn = unfp16(fp16(d0)), unfp16(fp16(m0)); M = zeros(UInt8, 12)
			for b in 0:7
				a = ms > 0 ? u8(fmin(qr(63f0 * bs[b+1] / ms), 63f0)) : 0x00; c = mm > 0 ? u8(fmin(qr(63f0 * mn[b+1] / mm), 63f0)) : 0x00
				b < 4 ? (M[b+1] = a; M[b+5] = c) : (M[b+5] = (a & 0x0f) | (c & 0x0f) << 4; M[b-3] |= (a >> 4) << 6; M[b+1] |= (c >> 4) << 6)
			end
			for b in 0:7
				a, c = ks(M, b); d = sd * F(a); m = sn * F(c)
				if d != 0; for i in 32b+1:32b+32; cd[i] = u8(cl(qr((x[i] + m) / d), 0, L)) end end
			end
			hg = zeros(UInt8, 32); pk = zeros(UInt8, 128)
			for g in 0:64:255, i in 0:31
				pk[g÷2+i+1] = (cd[g+i+1] & 0x0f) | (cd[g+i+33] & 0x0f) << 4
				hg[i+1] |= (cd[g+i+1] >> 4) << (g ÷ 32) | (cd[g+i+33] >> 4) << (g ÷ 32 + 1)
			end
			put_half(o, d0); put_half(o, m0); append!(o, M); B == 5 && append!(o, hg); append!(o, pk)
		end
	elseif q == :Q8K
		for x in ch(256)
			M = x[lm(i -> abs(x[i]), 1:256)]; iv = M == 0 ? 0f0 : -127f0 / M; c = [i8(cl(qr(iv * v), -128, 127)) for v in x]
			append!(o, le(iv == 0 ? 0f0 : 1 / iv), reinterpret(UInt8, c))
			for k in 0:15
				append!(o, le(Int16(sum(@view c[16k+1:16k+16]))))
			end
		end
	elseif q == :NF4
		k = cf.quantization_block; m = [Float64(k); NF4]; d = zeros(UInt8, cld(n, 2))
		for p in 0:k:n-1
			v = view(A, p+1:min(p + k, n)); sc = abs(v[lm(i -> abs(v[i]), eachindex(v))]); push!(m, sc)
			for (j, w) in enumerate(v)
				i = p + j - 1; c = fm(t -> (y = (sc == 0 ? 0.0 : w / sc) - NF4[t]; y * y), 1:16) - 1; d[i÷2+1] |= UInt8(c) << (i % 2 * 4)
			end
		end
		return d, m
	elseif q == :IQ4NL
		for x in ch(32); s, c = i4f(x, -1); put_half(o, s); for i in 1:16; push!(o, c[i] | c[i+16] << 4) end end
	elseif q == :IQ4XS
		for x in ch(256)
			S = zeros(F, 8); cd = zeros(UInt8, 256); mx = ex = 0f0
			for b in 0:7; s, c = i4f(view(x, 32b+1:32b+32), 7); S[b+1] = s; cd[32b+1:32b+32] = c; abs(s) > ex && (ex = abs(s); mx = s) end
			sc = -mx / 32f0; sd = unfp16(fp16(sc)); hg = 0x0000; lw = zeros(UInt8, 4)
			for b in 0:7
				sv = sc == 0 ? Int8(0) : i8(cl(qr(S[b+1] / sc), -32, 31)); c = (sv + Int8(32)) % UInt8
				lw[b÷2+1] |= (c & 0x0f) << (b % 2 * 4); hg |= UInt16(c >> 4) << 2b; d = sd * F(sv); iv = d == 0 ? 0f0 : 1 / d
				for i in 32b+1:32b+32; cd[i] = i4c(x[i] * iv) end
			end
			put_half(o, sc); append!(o, le(hg), lw); for b in 0:7, i in 1:16; push!(o, cd[32b+i] | cd[32b+i+16] << 4) end
		end
	elseif q in (:IQ2XXS, :IQ2XS, :IQ1S, :IQ1M)
		require(length(I) == n && all(v -> isfinite(v) && v >= 0, I) && any(>(0), I), "GGML $(quantization(f.code)) requires trained importance weights")
		o = q in (:IQ1S, :IQ1M) ? iq1(V, F.(I), q == :IQ1M) : iq2(V, F.(I), q == :IQ2XXS, q == :IQ2XS)
	else
		o = q == :IQ2S ? iq2(V, nothing, false, false) : iq3(V, q == :IQ3S)
	end
	o, Float64[]
end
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
		with_tape(materialize_saved_graph(s, x, g, load_config()), x, Float64[], g, s.precision, s.model._loss) do t
			inject_bn_stats(t, s.bn_stats)
			forward(t)
			predictions(t)
		end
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
	ta = tg[1:tv]
	with_tape(st.graph, p.samples[1:tr*p.features], ta, g, c.precision, m._loss) do tp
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
		vt(x, y) = with_tape(gw, x, y, g, c.precision, m._loss) do v
			inject_bn_stats(v, st.bn_stats)
			forward(v)
			predictions(v)
		end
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
Recipe.structural(v) = (require(isfinite(v) && isinteger(v) && typemin(Int32) <= v <= typemax(Int32), "node structural argument is invalid"); Int32(v))
Recipe.narrow(v, role) = (0 <= v <= typemax(Int32) || err("$role exceeds i32"); Int32(v))
Recipe.graph_rows_buffer(s::Shape, rows, item) = checked_mul(checked_mul(rows, elements(s), "node elements"), item, "node bytes")
function Recipe.node_context(n::Node, rows, item)
	out = n.output
	count = if n.op == PElementwise
		parts = min(checked_mul(rows, elements(out), "program batch"), NATIVE_SCALAR_PARTITIONS)
		checked_mul(parts, n.parameters, "scalar gradient partials")
	elseif n.op == PPredictor
		workspace = checked_add(Int(n.argument[1]), Int(n.argument[2]), "predictor workspace")
		checked_mul(workspace, rows, "predictor batch")
	elseif n.op == PAttention
		r = checked_mul(rows, out.length, "attention statistics rows")
		checked_mul(checked_mul(r, Int(n.argument[1]), "attention statistics heads"), 2, "attention statistics")
	elseif n.op == PScan
		batch = checked_mul(rows, elements(out), "scan batch")
		states = checked_mul(2 * Int(n.argument[1]) + 1, batch, "scan states")
		grad = checked_mul(rows, n.parameters, "scan gradients")
		tmp = checked_mul(checked_mul(2, rows, "scan scratch"), out.channels, "scan scratch")
		checked_add(states, checked_add(grad, tmp, "scan scratch"), "scan")
	elseif n.op == PPool
		return checked_mul(checked_mul(rows, elements(out), "pool context"), sizeof(UInt64), "pool context bytes")
	elseif n.op == PNormalize
		groups = max(out.channels, checked_mul(rows, out.length, "layer groups"))
		checked_mul(4, groups, "normalization context")
	else
		1
	end
	checked_mul(max(1, count), item, "context bytes")
end
# recipe.rs 10643-13468: NativeTape, Buffer, Kernel, Cuda, Hsa, Gpu, NativeProgram, devices (no CPU device). Budget 72,000. Needs GPU.
# Bind the system GPU drivers at runtime. No driver handles in the package image.
const CU_SYMBOLS = (:cuInit, :cuDriverGetVersion, :cuDeviceGetCount, :cuDeviceGet, :cuDeviceGetName, :cuDeviceGetAttribute,
	:cuDeviceTotalMem_v2, :cuCtxCreate_v2, :cuCtxDestroy_v2, :cuCtxSetCurrent, :cuCtxSynchronize, :cuModuleLoadData,
	:cuModuleUnload, :cuModuleGetFunction, :cuFuncGetAttribute, :cuOccupancyMaxActiveBlocksPerMultiprocessor,
	 :cuMemAlloc_v2, :cuMemFree_v2, :cuMemcpyHtoD_v2, :cuMemcpyDtoH_v2, :cuLaunchKernel, :cuGetErrorName)
struct Drv; library::Ptr{Cvoid}; f::Dict{Symbol,Ptr{Cvoid}} end
function drv_open(lib, syms)
	l = Libdl.dlopen(lib; throw_error=false)
	l===nothing && return nothing
	try
		Drv(l,Dict(s => Libdl.dlsym(l,s) for s in syms))
	catch
		Libdl.dlclose(l)
		rethrow()
	end
end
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
		CuDevice(i, h[], String(nm[1:something(findfirst(iszero,nm),257)-1]), "sm_$(at(Cint(75)))$(at(Cint(76)))", at(Cint(16)), m[])  # compute major/minor, SM count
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
hs_info_string(d, a::UInt64, k) = (b = zeros(UInt8, 64); hs_check(d, ccall(d.f[:hsa_agent_get_info], Cint, (UInt64, Cint, Ptr{UInt8}), a, k, b), "agent info $k"); String(b[1:something(findfirst(iszero,b),65)-1]))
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
	try
		hs_check(d, ccall(d.f[:hsa_amd_agents_allow_access], Cint, (UInt32, Ref{UInt64}, Ptr{UInt32}, Ptr{Cvoid}), 1, Ref(agent), C_NULL, o[]), "allow access")
	catch
		hs_free(d,o[])
		rethrow()
	end
	o[]
end
hs_free(d, p::Ptr{Cvoid}) = hs_check(d, ccall(d.f[:hsa_amd_memory_pool_free], Cint, (Ptr{Cvoid},), p), "free")
hs_copy(d, dst::Ptr, src::Ptr, n) = hs_check(d, ccall(d.f[:hsa_memory_copy], Cint, (Ptr{Cvoid}, Ptr{Cvoid}, Csize_t), dst, src, n), "copy")

struct HSA
	agent::UInt64
	cpu::UInt64
	vram::UInt64
	kernarg::UInt64
end
struct CUDA
	handle::Cint
	sm_lds::Int
	registers::Int
	threads::Int
end
mutable struct Gpu
	name::String
	native_target::BackendTarget
	memory::UInt64
	cus::Int
	wave::Int
	workgroup::Int
	shared_limit::Int
	driver::Drv
	device::Union{HSA,CUDA}
	dispatch::ReentrantLock
	context::Ptr{Cvoid}
	completion::UInt64
end
function card(name,t,m,cu,w,wg,lds,d,device)
	require(cu>0 && w>0 && wg>=w && lds>0,"$name has no resident wave")
	Gpu(name,t,m,cu,w,wg,lds,d,device,ReentrantLock(),C_NULL,0)
end
function load_amd()
	d = hs_open()
	d===nothing && err("AMD runtime is absent")
	hs_check(d,ccall(d.f[:hsa_init],Cint,()),"initialization")
	gpus = Gpu[]
	try
		cpus = filter(a->hs_info(d,a,17,UInt32)==0,hs_agents(d))
		isempty(cpus) && err("AMD CPU agent is absent")
		cpu = first(cpus)
		for h in hs_devices(d)
			h.target in ("gfx900","gfx1101") || continue
			a = h.agent
			(hs_info(d,a,0xa114,UInt64)&1)==0 || continue
			query(k) = Int(hs_info(d,a,k,UInt32))
			node, workgroup, cus = query(0xa004),query(8),query(0xa014)
			cus<=h.cus || err("AMD cooperative CU count exceeds available CUs")
			props = readlines("/sys/class/kfd/kfd/topology/nodes/$node/properties")
			prop(k) = parse(Int,split(first(filter(s->startswith(s,k*" "),props)))[2])
			gfx = prop("gfx_target_version")
			target = "gfx$(gfx÷10000)$(gfx÷100%100)$(gfx%100)"
			target == h.target || err("AMD agent and KFD target disagree")
			mem = Ref{UInt64}(0)
			pool = hs_pool(d,a,UInt32(4))
			hs_check(d,ccall(d.f[:hsa_amd_memory_pool_get_info], Cint,(UInt64,Cint,Ref{UInt64}),pool,2,mem),"VRAM size")
			dev = HSA(a,cpu,pool,hs_pool(d,cpu,UInt32(1)))
			push!(gpus,card("amd$(length(gpus))",BackendTarget(Amd,target),mem[],cus,h.wave,workgroup,prop("lds_size_in_kb")*1024,d,dev))
		end
		isempty(gpus) && err("AMD GPU for gfx900 or gfx1101 is absent")
		gpus
	catch
		ccall(d.f[:hsa_shut_down],Cint,())
		rethrow()
	end
end
function load_nvidia()
	d = cu_open()
	d===nothing && err("NVIDIA runtime is absent")
	gpus = Gpu[]
	for h in cu_devices(d)
		h.target in ("sm_37","sm_52") || continue
		at(k) = (o = Ref{Cint}(0); cu_check(d,ccall(d.f[:cuDeviceGetAttribute],Cint,(Ref{Cint},Cint,Cint),o,k,h.handle),"attribute $k"); Int(o[]))
		at(18)==0 || continue
		dev = CUDA(h.handle,at(81),at(82),at(39))
		push!(gpus,card("nv$(length(gpus))",BackendTarget(Nvidia,h.target),h.memory,h.sms,at(10),at(1),min(at(8),dev.sm_lds),d,dev))
	end
	isempty(gpus) && err("NVIDIA GPU for sm_37 or sm_52 is absent")
	gpus
end
const DEVICES = Gpu[]
const INIT = ReentrantLock()
function Recipe.devices()
	lock(INIT) do
		if isempty(DEVICES)
			errors = String[]
			for loader in (load_amd,load_nvidia)
				try
					append!(DEVICES,loader())
				catch e
					e isa Union{RecipeError,ErrorException,Base.IOError,SystemError} || rethrow()
					push!(errors,sprint(showerror,e))
				end
			end
			isempty(DEVICES) && err(join(errors,"; "))
			atexit(close_devices)
		end
		DEVICES
	end
end
hostname() = strip(read("/etc/hostname",String))
function Recipe.device(name=nothing)
	gpus = devices()
	if name===nothing
		length(gpus)==1 || err("multiple GPUs require named selection")
		return first(gpus)
	end
	for g in gpus
		g.name == name && return g
	end
	err("GPU $(fmts(name)) is absent")
end
function Recipe.selected_gpu()
	n = get(ENV,"RECIPE_DEVICE",nothing)
	n===nothing && return device()
	for g in devices()
		(g.name==n || "$(hostname()):$(g.name)"==n) && return g
	end
	err("GPU $(fmts(n)) is absent")
end
Recipe.native_target_label(t::BackendTarget) = t.architecture
function activate(g)
	d = g.driver
	if g.device isa CUDA
		if g.context==C_NULL
			ptr = Ref{Ptr{Cvoid}}(C_NULL)
			cu_check(d,ccall(d.f[:cuCtxCreate_v2],Cint,(Ref{Ptr{Cvoid}},Cuint,Cint),ptr,0,g.device.handle),"context creation")
			g.context=ptr[]
		end
		cu_check(d,ccall(d.f[:cuCtxSetCurrent],Cint,(Ptr{Cvoid},),g.context),"context")
	end
end
function close_devices()
	shutdown = nothing
	for g in DEVICES
		lock(g.dispatch) do
			d = g.driver
			if g.device isa HSA
				g.completion != 0 && ccall(d.f[:hsa_signal_destroy],Cint,(UInt64,),g.completion)
				g.context != C_NULL && ccall(d.f[:hsa_queue_destroy],Cint,(Ptr{Cvoid},),g.context)
				shutdown = d
			elseif g.context != C_NULL
				ccall(d.f[:cuCtxDestroy_v2],Cint,(Ptr{Cvoid},),g.context)
			end
			g.context=C_NULL
			g.completion=0
		end
	end
	shutdown===nothing || ccall(shutdown.f[:hsa_shut_down],Cint,())
	empty!(DEVICES)
end


function schedule(g, graph, rows, precision)
	v(k) = Int(narrow(natural(replace(k,'-'=>' '),MR[k]), replace(k,'-'=>' ')))
	param(k) = v("contraction-"*k)
	shapes = native_contraction_shapes(graph,rows)
	limits = Tile(1,1,1)
	best, dominant = -1,0
	directions(s) = (s.forward,s.gradient,s.previous)
	for (i,s) in enumerate(shapes)
		s===nothing && continue
		for t in directions(s)
			limits = Tile(max(limits.m,t.m),max(limits.n,t.n),max(limits.k,t.k))
		end
		t = s.gradient
		work = checked_mul(checked_mul(Int(t.m),Int(t.n),"native contraction output work"),Int(t.k),"native contraction work")
		if work>best
			best, dominant = work,i
		end
	end
	t = dominant==0 ? limits : shapes[dominant].gradient
	fr, ck = param("fragment-k"),param("chunk-k")
	ck % fr == 0 || err("contraction chunk K must be a multiple of the staging fragment")
	aligned = true
	for node in graph.nodes
		node.op==PAttention || continue
		heads = integer_argument(node.argument[1],"attention heads")
		heads>0 || err("attention heads are empty")
		aligned &= (node.output.channels÷heads)%fr == 0
	end
	matrix = g.native_target.backend==Amd && startswith(g.native_target.architecture,"gfx11") &&
		precision in (FP16,BF16,INT8,INT4) && min(t.m,t.n,t.k)>=fr && aligned
	waves = g.native_target.backend==Nvidia ? 1 :
		matrix ? clamp(cld(Int(t.m),fr),1,param("matrix-max-waves-per-workgroup")) : param("resident-waves-per-workgroup")
	block = checked_mul(g.wave,waves,"native contraction workgroup")
	# Reserve capacity for concurrent waves before choosing a tile.
	available = g.shared_limit÷bytes(precision)
	budget = available÷waves
	rm = min(param("register-m"),Int(limits.m))
	rn = min(param("register-n"),Int(limits.n),max(available÷block÷(rm+1),1))
	ratio = cld(bytes(native_precision(precision).state),bytes(precision))
	tile(z) = native_contraction_tile(z,rm,rn,block,budget,ck,ratio,matrix)
	cs = Union{Nothing,NativeContractionTiles}[]
	shared,owned = 1,1
	for s in shapes
		if s===nothing
			push!(cs,nothing)
			continue
		end
		c = NativeContractionTiles(tile(s.forward),tile(s.gradient),tile(s.previous),s.gradient,s.parameters)
		push!(cs,c)
		for x in directions(c)
			shared = max(shared,Int(native_contraction_shared_values(x,rm,rn,block,ck,ratio,matrix)))
			lanes = checked_mul(max(Int(x.m)÷rm,1),max(Int(x.n)÷rn,1),"native contraction lane count")
			owned = max(owned,cld(cld(Int(x.k),ck),max(block÷lanes,2)))
		end
	end
	extent = dominant==0 ? tile(t) : cs[dominant].gradient
	at = native_attention_tiles(graph,budget,v("attention-query-tile"))
	for (j,x) in enumerate(at)
		x===nothing && continue
		shared = max(shared,Int(native_attention_shared_values(x,x.m==graph.nodes[j].output.length)))
	end
	reg = checked_mul(rm,rn,"native contraction register tile")
	reduction = checked_mul(reg+rn,ratio,"native contraction register reduction")
	base = narrow(align(length(graph.parameters),NATIVE_SCRATCH_ROW_VALUES),"native gradient scratch base")
	plan = NativeSchedule(matrix,block,extent,rm,rn,reg,fr,ck,checked_mul(owned,reg,"native contraction chunk buffer"),
		checked_mul(owned,rn,"native contraction chunk bias buffer"),base,shared,cs,at)
	plan, reduction, waves
end


mutable struct Buffer
	gpu::Gpu
	address::VP
	size::Int
end
function allocate(g, n)
	n>=0 && UInt64(n)<=g.memory || err("GPU allocation exceeds device memory")
	activate(g)
	d = g.driver
	addr = if g.device isa HSA
		hs_allocate(d,g.device.vram,max(n,1),g.device.cpu)
	else
		p = Ref{UInt64}(0)
		cu_check(d,ccall(d.f[:cuMemAlloc_v2],Cint,(Ref{UInt64},Csize_t),p,max(n,1)),"allocation")
		VP(p[])
	end
	Buffer(g,addr,n)
end
function Base.close(b::Buffer)
	p = b.address
	p==C_NULL && return
	g = b.gpu
	activate(g)
	d = g.driver
	if g.device isa HSA
		hs_free(d,p)
	else
		cu_check(d,ccall(d.f[:cuMemFree_v2],Cint,(UInt64,),UInt(p)),"free")
	end
	b.address = C_NULL
end
function transfer(b::Buffer,host::Vector{UInt8},offset,upload)
	g = b.gpu
	n = length(host)
	label = upload ? "GPU byte write" : "GPU read"
	require(b.address != C_NULL && offset>=0 && checked_add(offset,n,label)<=b.size, "$label exceeds buffer")
	n==0 && return
	activate(g)
	d = g.driver
	p = b.address+offset
	if g.device isa HSA
		GC.@preserve host begin
			h = pointer(host)
			upload ? hs_copy(d,p,h,n) : hs_copy(d,h,p,n)
		end
	elseif upload
		cu_check(d,ccall(d.f[:cuMemcpyHtoD_v2],Cint,(UInt64,Ptr{UInt8},Csize_t),UInt(p),host,n),"upload")
	else
		cu_check(d,ccall(d.f[:cuCtxSynchronize],Cint,()),"synchronization")
		cu_check(d,ccall(d.f[:cuMemcpyDtoH_v2],Cint,(Ptr{UInt8},UInt64,Csize_t),host,UInt(p),n),"download")
	end
	nothing
end
function packed(v,c)
	w = bytes(c)
	o = Vector{UInt8}(undef,checked_mul(length(v),w,"GPU float upload"))
	for (j,x) in enumerate(v)
		n = pack(c,Float64(x))
		for k in 1:w
			o[(j-1)*w+k] = n % UInt8
			n >>= 8
		end
	end
	o
end
function download(b::Buffer,n,c,off=0)
	w = bytes(c)
	size = checked_mul(n,w,"GPU float download")
	require(off>=0 && size<=b.size-off,"GPU read exceeds buffer")
	raw = Vector{UInt8}(undef,size)
	transfer(b,raw,off,false)
	y = Vector{Float64}(undef,n)
	for i in 1:n
		h = UInt64(0)
		for k in w:-1:1
			h = (h<<8) | raw[(i-1)*w+k]
		end
		y[i] = unpack(c,h)
	end
	y
end


struct Kernel
	object::UInt64
	layout::String
	groups::UInt32
	block::UInt32
	fixed::UInt32
	kernarg::Int
	private::UInt32
end
thread_count(k) = TOOL.gthreads((groups=k.groups,block=k.block))
mutable struct Program
	gpu::Gpu
	artifact::NativeArtifact
	plan::NativeSchedule
	handle::UInt64
	forward::Kernel
	epoch::Kernel
	load::Union{Nothing,Kernel}
	dynamic::Int
	gradient_values::Int
	args::VP
	argbytes::Int
end
function hs_queue(g)
	g.context != C_NULL && return
	d = g.driver
	q = Ref{VP}(C_NULL)
	hs_check(d,ccall(d.f[:hsa_queue_create],Cint,(UInt64,UInt32,UInt32,VP,VP,UInt32,UInt32,Ref{VP}),
		g.device.agent,256,2,C_NULL,C_NULL,typemax(UInt32),typemax(UInt32),q),"cooperative queue creation")
	try
		s = Ref{UInt64}(0)
		hs_check(d,ccall(d.f[:hsa_signal_create],Cint,(Int64,UInt32,Ptr{UInt64},Ref{UInt64}),0,0,C_NULL,s),"signal creation")
		g.context,g.completion = q[],s[]
	catch
		ccall(d.f[:hsa_queue_destroy],Cint,(VP,),q[])
		rethrow()
	end
end
function hs_module(g,a)
	d = g.driver
	reader,exe = Ref{UInt64}(0),Ref{UInt64}(0)
	hs_check(d,ccall(d.f[:hsa_code_object_reader_create_from_memory],Cint,(Ptr{UInt8},Csize_t,Ref{UInt64}),
		a,length(a),reader),"native code-object reader")
	try
		hs_check(d,ccall(d.f[:hsa_executable_create_alt],Cint,(Cint,Cint,VP,Ref{UInt64}),1,0,C_NULL,exe),"native executable creation")
		hs_check(d,ccall(d.f[:hsa_executable_load_agent_code_object],Cint,(UInt64,UInt64,UInt64,VP,VP),
			exe[],g.device.agent,reader[],C_NULL,C_NULL),"native code-object load")
		hs_check(d,ccall(d.f[:hsa_executable_freeze],Cint,(UInt64,VP),exe[],C_NULL),"native executable freeze")
		exe[]
	catch
		exe[] != 0 && ccall(d.f[:hsa_executable_destroy],Cint,(UInt64,),exe[])
		rethrow()
	finally
		ccall(d.f[:hsa_code_object_reader_destroy],Cint,(UInt64,),reader[])
	end
end
function hs_kernel(g,mod,name,layout,waves)
	d = g.driver
	s = Ref{UInt64}(0)
	hs_check(d,ccall(d.f[:hsa_executable_get_symbol_by_name],Cint,(UInt64,Cstring,Ref{UInt64},Ref{UInt64}),
		mod,name*".kd",Ref(g.device.agent),s),"kernel lookup")
	info(k,T=UInt32) = hs_symbol_info(d,s[],k,T)
	fixed = info(13)
	geo = amd_resources(g.cus,g.wave,g.workgroup,g.shared_limit,waves,(shared=fixed,max_block=g.workgroup))
	Kernel(info(22,UInt64),layout,geo.groups,geo.block,fixed,info(11),info(14))
end

# The implicit block is part of the kernel argument segment. The cooperative
# grid's sync record follows the largest segment, shared by serialized launches.
const IMPLICIT_BYTES = 256
const GRID_PTR_OFFSET = 88
const GRID_BYTES = 48
const GRID_GROUPS_OFFSET = 40
struct Packet
	header::UInt16
	setup::UInt16
	bx::UInt16
	by::UInt16
	bz::UInt16
	reserved::UInt16
	gx::UInt32
	gy::UInt32
	gz::UInt32
	private::UInt32
	group::UInt32
	object::UInt64
	kernarg::VP
	padding::UInt64
	signal::UInt64
end
function hs_launch(p,k,args,shared)
	g = p.gpu
	d = g.driver
	count = Int(k.groups)
	0<count<=typemax(UInt16) && 0<k.block<=typemax(UInt16) || err("native AMD grid size is invalid")
	size = sizeof(Packet)
	size==64 || err("native HSA packet size is invalid")
	argv = p.args
	sync = argv+p.argbytes
	ccall(:memset,VP,(VP,Cint,Csize_t),argv,0,p.argbytes+GRID_BYTES)
	off = 0
	for (word,kind) in zip(args,k.layout)
		width = kind-'0'
		off = align(off,width)
		require(off+width<=k.kernarg && k.kernarg<=p.argbytes,"native HSA KERNARG layout is invalid")
		if width==8
			unsafe_store!(Ptr{UInt64}(argv+off),word)
		else
			unsafe_store!(Ptr{UInt32}(argv+off),word % UInt32)
		end
		off+=width
	end
	implicit = align(off,8)
	k.kernarg==implicit+IMPLICIT_BYTES || err("native HSA KERNARG layout is invalid")
	unsafe_store!(Ptr{UInt32}(sync+GRID_GROUPS_OFFSET),k.groups)
	unsafe_store!(Ptr{UInt64}(argv+implicit+GRID_PTR_OFFSET),UInt64(sync))
	hs_queue(g)
	q = g.context
	base = unsafe_load(Ptr{VP}(q+8))
	doorbell = unsafe_load(Ptr{UInt64}(q+16))
	n = unsafe_load(Ptr{UInt32}(q+24))
	base != C_NULL && ispow2(n) || err("invalid HSA dispatch queue")
	value = Packet(1,1,k.block,1,1,0,thread_count(k),1,1,k.private,shared,k.object,argv,0,g.completion)
	# Resolve all functions before claiming a slot. Publish the ready header last.
	store = d.f[:hsa_signal_store_screlease]
	wait_signal = d.f[:hsa_signal_wait_scacquire]
	ccall(store,Cvoid,(UInt64,Int64),g.completion,1)
	i = ccall(d.f[:hsa_queue_add_write_index_scacq_screl],UInt64,(VP,UInt64),q,1)
	packet = base+Int(i & UInt64(n-1))*size
	unsafe_store!(Ptr{Packet}(packet),value)
	unsafe_store!(Ptr{UInt32}(packet),UInt32(2 | 2<<9 | 2<<11 | 1<<16),:release)
	ccall(store,Cvoid,(UInt64,Int64),doorbell,reinterpret(Int64,i))
	s = ccall(wait_signal,Int64,(UInt64,Cint,Int64,UInt64,Cint),g.completion,0,0,typemax(UInt64),1)
	s==0 || err("native AMD dispatch failed")
	nothing
end


function cu_module(g,artifact)
	d = g.driver
	handle = Ref{VP}(C_NULL)
	last(artifact)==0 || err("native PTX is not terminated")
	cu_check(d,ccall(d.f[:cuModuleLoadData],Cint,(Ref{VP},Ptr{UInt8}),handle,artifact),"native module load")
	UInt64(handle[])
end
function cu_kernel(g,mod,name,layout,waves,dynamic)
	d = g.driver
	dev = g.device
	h = Ref{VP}(C_NULL)
	cu_check(d,ccall(d.f[:cuModuleGetFunction],Cint,(Ref{VP},VP,Cstring),h,VP(mod),name),"native symbol lookup")
	function attr(k)
		x = Ref{Cint}(0)
		cu_check(d,ccall(d.f[:cuFuncGetAttribute],Cint,(Ref{Cint},Cint,VP),x,k,h[]),"native function attribute")
		Int(x[])
	end
	limit, fixed, regs = attr(0),attr(1),attr(4)
	require(limit>0 && fixed>=0 && regs>0,"NVIDIA native symbol resources are invalid")
	require(min(dev.registers÷(regs*g.wave), dev.threads÷g.wave)>0,"NVIDIA native symbol has no resident wave")
	geo = nvidia_resources(g.cus,g.wave,g.workgroup,g.shared_limit,dev.sm_lds,waves,(shared=fixed,max_block=limit))
	active = Ref{Cint}(0)
	cu_check(d,ccall(d.f[:cuOccupancyMaxActiveBlocksPerMultiprocessor],Cint,(Ref{Cint},VP,Cint,Csize_t),
		active,h[],geo.block,dynamic),"native occupancy query")
	active[]>0 || err("NVIDIA native symbol has no resident workgroup")
	Kernel(UInt64(h[]),layout,geo.groups,geo.block,fixed,0,0)
end
function cu_launch(p,k,args,dynamic)
	d = p.gpu.driver
	GC.@preserve args begin
		ptrs = VP[pointer(args,i) for i in eachindex(args)]
		cu_check(d,ccall(d.f[:cuLaunchKernel],Cint,(VP,Cuint,Cuint,Cuint,Cuint,Cuint,Cuint,Cuint,VP,Ptr{VP},VP),
			VP(k.object),k.groups,1,1,k.block,1,1,dynamic,C_NULL,ptrs,C_NULL),"native dispatch")
	end
end


function unload(g,mod)
	d = g.driver
	if g.device isa HSA
		ccall(d.f[:hsa_executable_destroy],Cint,(UInt64,),mod)
	else
		ccall(d.f[:cuModuleUnload],Cint,(VP,),VP(mod))
	end
end
function Base.close(p::Program)
	g = p.gpu
	lock(g.dispatch) do
		p.handle==0 && return
		activate(g)
		try
			p.args==C_NULL || hs_free(g.driver,p.args)
		finally
			unload(g,p.handle)
			p.handle,p.args=0,C_NULL
		end
	end
end
function native_program(g,graph,rows,pr,loss)
	sc,reg,waves = schedule(g,graph,rows,pr)
	a = compile_model(g.native_target,graph,pr,loss,rows,sc)
	isempty(a.artifact) && err("native artifact is empty")
	reduction = checked_mul(Int(sc.block),reg,"native contraction lane reduction")
	gradient = native_gradient_values(length(graph.parameters),sc.contractions)
	dyn = checked_mul(max(Int(sc.shared_values),reduction),bytes(pr),"native model shared memory")
	amd = g.device isa HSA
	lock(g.dispatch) do
		activate(g)
		h = amd ? hs_module(g,a.artifact) : cu_module(g,a.artifact)
		args = C_NULL
		try
			kernel(name,layout,mem) = amd ? hs_kernel(g,h,name,layout,waves) : cu_kernel(g,h,name,layout,waves,mem)
			fw = kernel(NATIVE_FORWARD_SYMBOL,NATIVE_FORWARD_LAYOUT,dyn)
			ep = kernel(NATIVE_EPOCH_SYMBOL,a.precision.epoch_layout,dyn)
			ld = isempty(a.storage) ? nothing : kernel(NATIVE_MODEL_LOAD_SYMBOL,NATIVE_MODEL_LOAD_LAYOUT,0)
			for k in (fw,ep,ld)
				k===nothing && continue
				k.block==sc.block || err("native kernel block differs from schedule")
				dyn+k.fixed <= g.shared_limit || err("native model exceeds resident device shared memory")
			end
			sz = align(max(fw.kernarg,ep.kernarg,ld===nothing ? 0 : ld.kernarg),8)
			if amd
				args = hs_allocate(g.driver,g.device.kernarg,sz+GRID_BYTES,g.device.agent)
			end
			Program(g,a,sc,h,fw,ep,ld,dyn,gradient,args,sz)
		catch
			args==C_NULL || hs_free(g.driver,args)
			unload(g,h)
			rethrow()
		end
	end
end
function launch(p,k,argv)
	INTERRUPTED[] && err("interrupted before native dispatch")
	length(argv)==length(k.layout) || err("native argument count is invalid")
	args = UInt64[x isa Buffer ? UInt64(x.address) : x for x in argv]
	g = p.gpu
	dyn = k===p.load ? 0 : p.dynamic
	require(dyn+k.fixed<=g.shared_limit,"native shared memory exceeds device limit")
	lock(g.dispatch) do
		p.handle != 0 || err("native program is closed")
		activate(g)
		Base.disable_sigint() do
			g.device isa HSA ? hs_launch(p,k,args,dyn+k.fixed) : cu_launch(p,k,args,dyn)
		end
	end
	nothing
end


mutable struct Tape
	program::Program
	precision::NativePrecision
	buffers::Vector{Buffer}
	bn::Vector{Tuple{Int,Int}}
	best_loss::Vector{Float64}
	rows::UInt32
	parameters::Int
	step::UInt32
	output::Int
end
function sync_gpu(g)
	g.device isa CUDA || return
	activate(g)
	cu_check(g.driver,ccall(g.driver.f[:cuCtxSynchronize],Cint,()),"synchronization")
end
function release(p,buffers)
	try
		sync_gpu(p.gpu)
	finally
		try
			for b in Iterators.reverse(buffers)
				close(b)
			end
		finally
			close(p)
		end
	end
end
Base.close(t::Tape) = release(t.program,t.buffers)
function Recipe.native_tape(graph::Graph,samples,targets,g,pr,loss)
	input, output = elements(graph.input),elements(graph.output)
	require(input>0 && !isempty(samples) && length(samples)%input==0,
		"model input batch expected a nonempty multiple of $input values, received $(length(samples))")
	rows = UInt32(narrow(length(samples)÷input,"native rows"))
	expected = checked_mul(Int(rows),output,"target batch")
	require(isempty(targets) || length(targets)==expected,"target batch expected 0 or $expected values, received $(length(targets))")
	n = length(graph.parameters)
	state = graph.state
	for (x,role) in ((state.moments,"saved optimizer moments"),(state.variances,"saved optimizer variances"),(graph.frozen,"frozen parameters"))
		isempty(x) || length(x)==n || err("$role have the wrong shape")
	end
	best = isempty(state.best_loss) ? [Inf,NaN,NaN,Inf] : copy(state.best_loss)
	length(best)==4 || err("saved loss state is invalid")
	step = UInt32(narrow(state.epoch,"optimizer epoch"))
	bn = [(i,x.output.channels) for (i,x) in enumerate(graph.nodes) if x.op==PNormalize && x.argument[1]==0.0]
	p = native_program(g,graph,Int(rows),pr,loss)
	buffers = Buffer[]
	function send(x)
		b = allocate(g,length(x))
		push!(buffers,b)
		transfer(b,x,0,true)
		b
	end
	try
		c = p.artifact.precision
		l = p.artifact.layout
		clear(n) = send(zeros(UInt8,max(1,n)))
		# Buffer order matches the twelve pointer arguments to recipe_model_epoch.
		send(packed(samples,c.model))
		send(packed(isempty(targets) ? [0.0] : targets,c.model))
		w = send(packed(n==0 ? [0.0] : graph.parameters,c.model))
		isempty(graph.frozen) ? clear(n) : send(graph.frozen)
		for v in (state.moments,state.variances)
			isempty(v) ? clear(max(1,n)*bytes(c.state)) : send(packed(v,c.state))
		end
		clear(checked_mul(max(p.gradient_values,1),bytes(c.model),"native gradient allocation"))
		clear(bytes(c.state))
		clear(length(samples)*bytes(c.model))
		clear(l.values_bytes)
		clear(l.contexts_bytes)
		clear(l.adjoints_bytes)
		if p.load!==nothing
			storage = send(p.artifact.storage)
			launch(p,p.load,(w,storage,thread_count(p.load)))
			sync_gpu(g)
			close(pop!(buffers))
		end
		Tape(p,c,buffers,bn,best,rows,n,step,output)
	catch
		release(p,buffers)
		rethrow()
	end
end
function Recipe.with_tape(f,args...)
	t = native_tape(args...)
	try
		f(t)
	finally
		close(t)
	end
end
function Recipe.forward(t::Tape)
	p = t.program
	b = t.buffers
	launch(p,p.forward,(b[1],b[3],b[10],b[11],t.rows,thread_count(p.forward)))
end
function Recipe.inject_bn_stats(t::Tape,stats)
	expected = sum(x->2*x[2],t.bn;init=0)
	expected==length(stats) || err("batch normalization expected $expected saved statistics, received $(length(stats))")
	offset = 0
	for (node,channels) in t.bn
		data = packed(@view(stats[offset+1:offset+2channels]),t.precision.model)
		transfer(t.buffers[11],data,t.program.artifact.layout.contexts[node],true)
		offset+=2channels
	end
	nothing
end
function Recipe.extract_bn_stats(t::Tape)
	stats = Float64[]
	for (node,channels) in t.bn
		append!(stats,download(t.buffers[11],2channels,t.precision.model,t.program.artifact.layout.contexts[node]))
	end
	stats
end
function Recipe.predictions(t::Tape)
	offsets = t.program.artifact.layout.values
	isempty(offsets) && err("native model has no output arena")
	y = download(t.buffers[10],Int(t.rows)*t.output,t.precision.model,last(offsets))
	all(isfinite,y) || err("device $(t.program.gpu.name) produced a nonfinite prediction")
	y
end
function Recipe.epoch(t::Tape,rate,tolerance,c)
	require(t.step>0,"optimizer epoch is absent")
	p,s = t.program,t.precision.state
	b1,b2 = below_one(s,c.beta1),below_one(s,c.beta2)
	values = (rate,b1,b2,powi(b1,t.step),powi(b2,t.step),optimizer_epsilon(s,c.epsilon),c.decay)
	encoded = map(x->pack(s,x),values)
	launch(p,p.epoch,(t.buffers...,t.rows,thread_count(p.epoch),encoded...,t.step))
	loss = first(download(t.buffers[8],1,s))
	loss,observe(t,loss,tolerance)
end
function Recipe.observe(t::Tape,loss,tol)
	old,prev,arm,saved = t.best_loss
	best = loss<old ? loss : old
	trigger = isfinite(arm) && loss>prev*(2-tol) && tol>0
	t.best_loss[1] = best
	t.best_loss[2] = loss
	t.best_loss[3] = trigger ? NaN : isfinite(prev) && prev<saved && loss<saved ? best : arm
	trigger && (t.best_loss[4]=best)
	trigger
end
function Recipe.advance(t::Tape)
	t.step < typemax(UInt32) || err("optimizer epoch overflows")
	t.step += UInt32(1)
end
Recipe.weights(t::Tape) = download(t.buffers[3],t.parameters,t.precision.model)
Recipe.optimizer_state(t::Tape) = (weights(t),download(t.buffers[5],t.parameters,t.precision.state),download(t.buffers[6],t.parameters,t.precision.state))
function Recipe.capture(t::Tape,g::Graph)
	g.parameters,g.state.moments,g.state.variances = optimizer_state(t)
	g.state.epoch = Int(t.step)
	g.state.best_loss = copy(t.best_loss)
	nothing
end
Recipe.tape_tile(t::Tape) = t.program.plan.tile
function Recipe.tape_schedule(t::Tape)
	fmt(e) = "$(e.m)x$(e.n)x$(e.k)"
	items = [(fmt(c.forward),fmt(c.gradient),fmt(c.previous)) for c in t.program.plan.contractions if c!==nothing]
	isempty(items) && return ""
	x = items[1][1]
	all(z->z==x,Iterators.flatten(items)) ? x : join((join(row,'/') for row in items),' ')
end
Recipe.print_devices(t::Tape) = println(stderr,hostname(),":",t.program.gpu.name,".",label(t.precision.model))
function Recipe.checkpoint(path,schema,stored,t::Tape)
	if isfile(path)
		existing = try
			last(load_semantic(path))
		catch e
			e isa RecipeError || rethrow()
			nothing
		end
		if existing!==nothing && !isempty(existing)
			best = existing[1].state.best_loss
			!isempty(best) && first(best)<=t.best_loss[1] && return
		end
	end
	capture(t,stored.graph)
	save_semantic(path,schema,[stored])
end

end

# ==== ML ====
@sec ML begin
# recipe.rs 13469-14871: surrogate, predictor programs, trees, SVM, forest, Bayes, XGBoost, LightGBM, CatBoost, k-means, kNN. Budget 36,000. Parity: predictions.
# Rust indices stay 0-based: rows, features, nearest's index, parallel_map's argument, predictor slots. next_random(::Ref{UInt64}).
# Uses structural, native_tape, forward, predictions, advance, epoch, capture (GPU) and compile (GRAPH).
# Exports to GRAPH: Recipe.ML.Predictor (fields program, predict(row, query)), Recipe.ML.fit(::Estimator, data, rows, config, exclude).
tc(x) = (b = reinterpret(Int64, Float64(x)); b ⊻ ((b >> 63) >>> 1))  # f64::total_cmp key
tb(x) = reinterpret(UInt64, x)
Recipe.distance(l, r) = ssum(t -> (t[1] - t[2])^2, zip(l, r))
function Recipe.nearest(q, s, F)
	b = nothing
	for i in 0:length(s)÷F-1
		d = distance(q, view(s, i*F+1:i*F+F)); (b === nothing || tc(d) < tc(b[2])) && (b = (i, d))
	end
	something(b, (0, Inf))
end
Recipe.next_random(s::Ref{UInt64}) = (s[] = s[] * 6364136223846793005 + 1442695040888963407)
"Work over 0-based 0:n-1 in per-thread chunks, results in index order; a worker's exception resumes on the caller."
function Recipe.parallel_map(n, f)
	s = max(1, cld(n, Threads.nthreads()))
	t = [Threads.@spawn map(f, a:min(a + s, n)-1) for a in 0:s:n-1]
	isempty(t) ? [] : reduce(vcat, map(x -> try fetch(x) catch e; throw(e isa TaskFailedException ? e.task.exception : e) end, t))
end
fit(e::Estimator, D, n, c, x) = e.fit(e.param, D, n, c, x)
Recipe.valid_estimator(_, _) = nothing
Recipe.positive_estimator(v, _) = require(v != 0, "estimator count $v is invalid")
Recipe.cluster_estimator(v, n) = require(v != 0 && v <= n, "kmeans cluster count $v is invalid for $n training rows")
Recipe.neighbor_estimator(v, n) = require(v != 0 && v < n, "knn neighbor count $v is invalid for $n training rows")

# ---- surrogate ----
const MSE = LossFunction(0)
function Recipe.graph_inputs(g::Graph, X, Y, n, gpu, p)
	k = checked_mul(n, elements(g.input), "estimator input slice")
	isempty(g.nodes) && return X[1:n*elements(g.output)]
	with_tape(g, X[1:k], Float64[], gpu, p, MSE) do t
		forward(t)
		predictions(t)
	end
end
Recipe.surrogate_model(h) = Model([Block(Operation(:layer, h), ATanh, nothing, 0x0000, false), Block(Operation(:layer, 1), ALinear, nothing, 0x0000, false)], MSE, 0x0000)
function Recipe.fit_surrogate(s::Shape, X, Y, h, gpu, c::Config)
	require(!isempty(Y), "surrogate requires teacher outputs"); n = length(Y)
	require(length(X) == checked_mul(n, elements(s), "surrogate samples"), "surrogate sample batch is invalid")
	P = Prepared(copy(X), copy(Y), 1, n, n, elements(s), DataSchema(), nothing, false, Float64[], Float64[], UInt64[], PredictorProgram[])
	g = compile(surrogate_model(h), P, Y, n, gpu, c, true)
	with_tape(g, X, Y, gpu, c.precision, MSE) do t
		for _ in 1:c.surrogate_epochs
			advance(t)
			epoch(t, c.surrogate_rate, 0.0, c)
		end
		capture(t, g)
	end
	fill!(g.frozen, 0x01)
	g
end

# ---- predictor programs ----
function Recipe.evaluate(p::PredictorProgram, row, q)
	L, S, c, T = zeros(p.locals), sizehint!(Float64[], p.stack), p.code, p.table
	po() = isempty(S) ? err("predictor stack underflows") : pop!(S)
	for i in 1:2:length(c)-1
		o, a = structural(c[i]), c[i+1]
		sl(V, m) = (local k = structural(a); k < 0 && err("predictor index is negative"); k < length(V) ? k + 1 : err(m))
		if o == 0 push!(S, q[sl(q, "predictor feature is absent")])
		elseif o == 1 push!(S, Float64(row))
		elseif o == 2 push!(S, a)
		elseif o == 3 push!(S, L[sl(L, "predictor local is absent")])
		elseif o == 4 v = po(); L[sl(L, "predictor local is absent")] = v
		elseif o == 5 push!(S, isempty(S) ? err("predictor stack underflows") : S[end])
		elseif 6 <= o <= 10 r = po(); l = po(); push!(S, o == 6 ? l + r : o == 7 ? l - r : o == 8 ? l * r : o == 9 ? l / r : Float64(l > r))
		elseif o == 11 n = po(); y = po(); push!(S, po() != 0 ? y : n)
		elseif o == 12
			k, x, F = rs(Int, abs(a)), a < 0, length(q); R = length(T) ÷ (F + 1)
			require(R * (F + 1) == length(T), "nearest table width is invalid")
			bd, bt = fill(floatmax(), k), zeros(k)
			for j in 0:R-1
				d, t = x && j == row ? floatmax() : distance(q, view(T, j*F+1:j*F+F)), T[R*F+j+1]
				for z in 1:k bd[z] > d && ((bd[z], d, bt[z], t) = (d, bd[z], t, bt[z])) end
			end
			push!(S, ssum(bt) / k)
		elseif o == 13
			F = length(q); require(length(T) == 3F && F != 0, "affine table width is invalid")
			push!(S, ssum(j -> (q[j] - T[j]) * T[F+j] * T[2F+j], 1:F))
		else err("invalid predictor opcode $o") end
	end
	require(length(S) == 1, "predictor stack has the wrong final depth")
	require(isfinite(S[1]), "predictor produced a nonfinite value"); S[1]
end
"PredictorBuilder: code, locals, depth, stack, table."
mutable struct PB; c::Vector{Float64}; l::Int; d::Int; s::Int; t::Vector{Float64} end
PB() = PB(Float64[], 0, 0, 0, Float64[])
e!(b, o, a=0.0, d=-1) = (append!(b.c, (Float64(Int32(o)), Float64(a))); b.d += d; b.s = max(b.s, b.d); b)
K!(b, v) = e!(b, POConstant, v, 1); F!(b, j) = e!(b, POFeature, j, 1); L!(b, j) = e!(b, POLoad, j, 1); S!(b, j) = e!(b, POStore, j)
C!(b) = e!(b, POChoose, 0, -2)
struct Predictor; program::PredictorProgram; predict::Function end
Predictor(p::PredictorProgram) = Predictor(p, (r, q) -> evaluate(p, r, q))
function fin(b)
	require(b.d == 1 && b.s != 0 && iseven(length(b.c)), "predictor program is invalid")
	require(all(isfinite, b.c), "predictor program contains a nonfinite value")
	Predictor(PredictorProgram(b.c, b.l, b.s, b.t))
end
"Table program: nearest (o=PONearest, a=±count) or affine."
tabled(T, o, a=0) = (b = PB(); b.t = T; fin(e!(b, o, a, 1)))
function Recipe.predict_rows(t::Predictor, X, F)
	require(F != 0, "teacher prediction has no features")
	convert(Vector{Float64}, parallel_map(length(X) ÷ F, r -> t.predict(r, view(X, r*F+1:r*F+F))))
end

# ---- trees: leaf = Float64, split = (feature, threshold, left, right) ----
tmean(R, t) = ssum(r -> t[r+1], R) / length(R)
ordr(X, F, R, f) = sort!([(X[r*F+f+1], r) for r in R]; by=v -> tc(v[1]))
part(X, F, R, f, h) = (filter(r -> X[r*F+f+1] < h, R), filter(r -> !(X[r*F+f+1] < h), R))
"Best split over each feature's ordered scan: g(n, s, l, q, ts, tq) → score or nothing, with l, q the sum and square sum of y over the s rows left and ts, tq the totals in sorted order; better(a, b)."
function scan(X, y, F, R, fs, m, g, better)
	b = nothing
	for f in fs
		o = ordr(X, F, R, f); n = length(o); l = q = ts = tq = 0.0
		for (_, r) in o ts += y[r+1]; tq += y[r+1] * y[r+1] end
		for s in 1:n-1
			v = y[o[s][2]+1]; l += v; q += v * v
			(s < m || n - s < m || o[s][1] >= o[s+1][1]) && continue
			e = g(n, s, l, q, ts, tq); e !== nothing && (b === nothing || better(e, b[1])) && (b = (e, f, (o[s][1] + o[s+1][1]) * 0.5))
		end
	end
	b
end
function ftree(X, y, F, R, d, C, m)
	(d == 0 || length(R) < 2m) && return tmean(R, y)
	b = scan(X, y, F, R, C, m, (n, s, l, q, ts, tq) -> (u = ts - l; q - l * l / s + (tq - q) - u * u / (n - s)), <)
	mn = tmean(R, y)
	(b === nothing || b[1] >= ssum(r -> (y[r+1] - mn)^2, R)) && return mn
	A, B = part(X, F, R, b[2], b[3]); (b[2], b[3], ftree(X, y, F, A, d - 1, C, m), ftree(X, y, F, B, d - 1, C, m))
end
etree(t, b) = t isa Float64 ? K!(b, t) : (K!(b, t[2]); F!(b, t[1]); e!(b, POGreater); etree(t[3], b); etree(t[4], b); C!(b))
tpred(t, s) = t isa Float64 ? t : tpred(s[t[1]+1] < t[2] ? t[3] : t[4], s)
xleaf(R, g, λ) = -ssum(r -> g[r+1], R) / (length(R) + λ)
function xtree(X, g, F, R, d, m, λ, γ)
	(d == 0 || length(R) < 2m) && return xleaf(R, g, λ)
	T = ssum(r -> g[r+1], R); p = T * T / (length(R) + λ)
	b = scan(X, g, F, R, 0:F-1, m, (n, s, l, _...) -> (u = T - l; G = 0.5 * (l * l / (s + λ) + u * u / ((n - s) + λ) - p); G > γ ? G : nothing), >)
	b === nothing && return xleaf(R, g, λ)
	A, B = part(X, F, R, b[2], b[3]); (b[2], b[3], xtree(X, g, F, A, d - 1, m, λ, γ), xtree(X, g, F, B, d - 1, m, λ, γ))
end
"Gradient boosting: base mean, then trees g(predictions) scaled by the boost rate."
function boost(g, D, n, c)
	Y, F = D.targets, D.features; b0 = ssum(view(Y, 1:n)) / n; P = fill(b0, n); b = K!(PB(), b0)
	for _ in 1:c.boost_iterations
		t = g(P); for i in 0:n-1 P[i+1] += c.boost_rate * tpred(t, view(D.samples, i*F+1:i*F+F)) end
		etree(t, b); K!(b, c.boost_rate); e!(b, POMultiply); e!(b, POAdd)
	end
	fin(b)
end

# ---- estimators ----
function Recipe.fit_svm(_, D::Prepared, n, c::Config, _)
	F, X, Y = D.features, D.samples, D.targets; require(n != 0 && F != 0, "SVM requires training rows and features")
	m, v, w = zeros(F), zeros(F), zeros(F)
	for i in 0:n-1, j in 1:F m[j] += X[i*F+j] / n end
	for i in 0:n-1, j in 1:F v[j] += (X[i*F+j] - m[j])^2 / n end
	ep = number("normalization epsilon", MT["normalization-epsilon"]); s = [1.0 / sqrt(x + ep) for x in v]
	b = ssum(view(Y, 1:n)) / n
	for _ in 1:c.svm_iterations
		g = c.svm_regularization .* w; bg = 0.0
		for i in 0:n-1
			r = b + ssum(j -> w[j] * (X[i*F+j] - m[j]) * s[j], 1:F) - Y[i+1]
			d = r > c.svm_epsilon ? 1.0 : r < -c.svm_epsilon ? -1.0 : 0.0; bg += d / n
			for j in 1:F g[j] += d * (X[i*F+j] - m[j]) * s[j] / n end
		end
		b -= c.svm_rate * bg; w .-= c.svm_rate .* g
	end
	p = K!(PB(), b); p.t = [m; s; w]; e!(p, POAffine, 0, 1); fin(e!(p, POAdd))
end
function Recipe.fit_forest(N, D::Prepared, n, c::Config, _)
	F = D.features; require(n >= c.tree_min_rows && F != 0, "forest requires enough training rows and features")
	k = clamp(rs(Int, ceil(F * c.forest_feature_fraction)), 1, F); st = Ref(UInt64(c.random_seed)); b = K!(PB(), 0.0)
	for _ in 1:N
		S = [Int(next_random(st) % n) for _ in 1:n]; C = collect(0:F-1)
		for i in F-1:-1:1 j = Int(next_random(st) % (i + 1)); C[i+1], C[j+1] = C[j+1], C[i+1] end
		etree(ftree(D.samples, D.targets, F, S, c.tree_depth, C[1:k], c.tree_min_rows), b); e!(b, POAdd)
	end
	K!(b, Float64(N)); fin(e!(b, PODivide))
end
function solve_linear(M, v, ep)
	w = length(v); require(length(M) == w * w && w != 0, "linear system shape is invalid"); A(r, c) = r * w + c + 1
	for c in 0:w-1
		p = c; for r in c+1:w-1 tc(abs(M[A(r, c)])) >= tc(abs(M[A(p, c)])) && (p = r) end
		require(abs(M[A(p, c)]) > ep, "linear system is singular")
		for e in 0:w-1 M[A(c, e)], M[A(p, e)] = M[A(p, e)], M[A(c, e)] end
		v[c+1], v[p+1] = v[p+1], v[c+1]; s = M[A(c, c)]
		for e in c:w-1 M[A(c, e)] /= s end; v[c+1] /= s
		for r in 0:w-1
			r == c && continue; f = M[A(r, c)]
			for e in c:w-1 M[A(r, e)] -= f * M[A(c, e)] end; v[r+1] -= f * v[c+1]
		end
	end
	require(all(isfinite, v), "linear system produced a nonfinite solution"); v
end
function Recipe.fit_bayes(_, D::Prepared, n, c::Config, _)
	F, X, Y = D.features, D.samples, D.targets; require(n != 0 && F != 0, "Bayes requires training rows and features")
	b, nv = PB(), c.bayes_noise_variance
	if !D.target_categorical
		m, tm, M, V = zeros(F), ssum(view(Y, 1:n)) / n, zeros(F * F), zeros(F)
		for i in 0:n-1, j in 1:F m[j] += X[i*F+j] / n end
		for i in 0:n-1, l in 1:F
			e = X[i*F+l] - m[l]; V[l] += e * (Y[i+1] - tm) / nv
			for r in 1:F M[(l-1)*F+r] += e * (X[i*F+r] - m[r]) / nv end
		end
		for j in 1:F M[(j-1)*F+j] += c.bayes_prior_precision end
		w = solve_linear(M, V, c.bayes_variance_epsilon); K!(b, tm - ssum(j -> w[j] * m[j], 1:F))
		for j in 1:F F!(b, j - 1); K!(b, w[j]); e!(b, POMultiply); e!(b, POAdd) end
		return fin(b)
	end
	cs = unique(tb, sort(Y[1:n]; by=tc)); require(!isempty(cs), "Bayes has no target class"); b.l = 4  # best score, best class, score, condition
	for (k, z) in enumerate(cs)
		R = [i for i in 0:n-1 if tb(Y[i+1]) == tb(z)]; N = length(R); m = zeros(F); v = fill(c.bayes_variance_epsilon, F)
		for i in R, j in 1:F m[j] += X[i*F+j] / N end
		for i in R, j in 1:F v[j] += (X[i*F+j] - m[j])^2 / N end
		K!(b, llog(N / n) - 0.5 * ssum(llog, v))
		for j in 1:F F!(b, j - 1); K!(b, m[j]); e!(b, POSubtract); e!(b, PODuplicate, 0, 1); e!(b, POMultiply); K!(b, -0.5 * (1.0 / v[j])); e!(b, POMultiply); e!(b, POAdd) end
		S!(b, 2)
		k == 1 && (L!(b, 2); S!(b, 0); K!(b, z); S!(b, 1); continue)
		L!(b, 2); L!(b, 0); e!(b, POGreater); S!(b, 3); L!(b, 3); L!(b, 2); L!(b, 0); C!(b); S!(b, 0); L!(b, 3); K!(b, z); L!(b, 1); C!(b); S!(b, 1)
	end
	fin(L!(b, 1))
end
function Recipe.fit_xgboost(_, D::Prepared, n, c::Config, _)
	require(n >= c.tree_min_rows && D.features != 0, "XGBoost requires enough training rows and features")
	boost(P -> xtree(D.samples, P .- D.targets[1:n], D.features, collect(0:n-1), c.tree_depth, c.tree_min_rows, c.xgboost_regularization, c.xgboost_min_gain), D, n, c)
end
function lsplit(X, y, F, R, nb, m)
	T = ssum(i -> y[i+1], R); Q = ssum(i -> y[i+1]^2, R); N = length(R); p = Q - T * T / N; b = nothing
	for f in 0:F-1
		x(i) = X[i*F+f+1]; lo = foldl((a, i) -> fmin(a, x(i)), R; init=Inf); hi = foldl((a, i) -> fmax(a, x(i)), R; init=-Inf)
		lo >= hi && continue
		w = (hi - lo) / nb; C, Su, Sq = zeros(Int, nb), zeros(nb), zeros(nb)
		for i in R k = Int(min(rs(UInt64, floor((x(i) - lo) / w)), UInt64(nb - 1))) + 1; C[k] += 1; Su[k] += y[i+1]; Sq[k] += y[i+1]^2 end
		lc, ls, lq = 0, 0.0, 0.0
		for k in 1:nb-1
			lc += C[k]; ls += Su[k]; lq += Sq[k]; rc = N - lc
			(lc < m || rc < m) && continue
			u = T - ls; G = p - (lq - ls * ls / lc) - ((Q - lq) - u * u / rc)
			G > 0 && (b === nothing || G > b[1]) && (b = (G, f, lo + w * k))
		end
	end
	b === nothing ? nothing : (b..., part(X, F, R, b[2], b[3])...)
end
function Recipe.fit_lightgbm(_, D::Prepared, n, c::Config, _)
	require(c.lightgbm_bins >= 2, "LightGBM histogram bins must be at least two")
	require(c.lightgbm_leaves >= 2 && n >= c.tree_min_rows && D.features != 0, "LightGBM requires at least two leaves and enough training rows and features")
	boost(D, n, c) do P
		y = D.targets[1:n] .- P; I = collect(0:n-1); N = Any[[I, tmean(I, y), nothing]]
		for _ in 2:c.lightgbm_leaves
			z = nothing
			for (k, d) in enumerate(N)
				d[3] === nothing || continue
				s = lsplit(D.samples, y, D.features, d[1], c.lightgbm_bins, c.tree_min_rows)
				s !== nothing && (z === nothing || tc(s[1]) >= tc(z[2][1])) && (z = (k, s))
			end
			z === nothing && break
			k, (_, f, h, A, B) = z; push!(N, [A, tmean(A, y), nothing], [B, tmean(B, y), nothing]); N[k][3] = (f, h, length(N) - 1, length(N))
		end
		mt(k) = (local s = N[k][3]; s === nothing ? N[k][2] : (s[1], s[2], mt(s[3]), mt(s[4]))); mt(1)
	end
end
"CatBoost borders per feature: (thresholds, bins) with bins[row] = thresholds the row's value is not left of."
function borders(X, F, n, k)
	map(0:F-1) do f
		v = unique(tb, sort([X[i*F+f+1] for i in 0:n-1]; by=tc)); d = max(length(v) - 1, 0)
		h = [(v[p+1] + v[p+2]) * 0.5 for p in (d <= k ? (0:d-1) : [(i + 1) * d ÷ (k + 1) for i in 0:k-1])]
		(h, [something(findfirst(t -> X[i*F+f+1] < t, h), length(h) + 1) - 1 for i in 0:n-1])
	end
end
function ordered_split(Bd, y, pm, cd, lv, pr, m)
	G = 1 << (lv + 1)
	r = parallel_map(length(Bd), f -> begin
		(h, bn), C, S, b = Bd[f+1], zeros(Int, G), zeros(G), nothing
		for (k, t) in enumerate(h)
			fill!(C, 0); fill!(S, 0.0); e = 0.0
			for i in pm g = (cd[i+1] | Int(bn[i+1] <= k - 1) << lv) + 1; e += (y[i+1] - S[g] / (C[g] + pr))^2; S[g] += y[i+1]; C[g] += 1 end
			all(x -> x == 0 || x >= m, C) && (b === nothing || e < b[1]) && (b = (e, t))
		end
		b
	end)
	z = nothing
	for (f, x) in enumerate(r) x !== nothing && (z === nothing || x[1] < z[1]) && (z = (x[1], f - 1, x[2])) end
	z === nothing ? nothing : (z[2], z[3])
end
function Recipe.fit_catboost(_, D::Prepared, n, c::Config, _)
	F, X = D.features, D.samples; require(n >= c.tree_min_rows && F != 0, "CatBoost requires enough training rows and features")
	require(c.tree_depth < 64, "CatBoost tree depth is too large")
	Bd = borders(X, F, n, c.catboost_borders); st = Ref(UInt64(c.random_seed))
	boost(D, n, c) do P
		y = D.targets[1:n] .- P; pm = collect(0:n-1)
		for i in n-1:-1:1 j = Int(next_random(st) % (i + 1)); pm[i+1], pm[j+1] = pm[j+1], pm[i+1] end
		cd = zeros(Int, n); sp = []
		for lv in 0:c.tree_depth-1
			s = ordered_split(Bd, y, pm, cd, lv, c.catboost_prior, c.tree_min_rows); s === nothing && break
			for i in 0:n-1 cd[i+1] |= Int(X[i*F+s[1]+1] < s[2]) << lv end; push!(sp, s)
		end
		su, ct = zeros(1 << length(sp)), zeros(Int, 1 << length(sp))
		for i in pm su[cd[i+1]+1] += y[i+1]; ct[cd[i+1]+1] += 1 end
		lf = su ./ (ct .+ c.catboost_prior)
		ob(l, k) = l == length(sp) ? lf[k+1] : (sp[l+1][1], sp[l+1][2], ob(l + 1, k | 1 << l), ob(l + 1, k)); ob(0, 0)
	end
end
"k-means over rows of width w, centres seeded from the first k rows; im = row importance or nothing → (centres, assignments)."
function cluster(Z, w, k, it, im)
	n = length(Z) ÷ w; require(w != 0 && k != 0 && k <= n, "kmeans cluster count is invalid")
	C, A, Ds = Z[1:k*w], zeros(Int, n), zeros(n); u(i) = im === nothing ? 1.0 : im[i+1]
	for _ in 1:it
		for i in 0:n-1 A[i+1], Ds[i+1] = nearest(view(Z, i*w+1:i*w+w), C, w) end
		for g in 0:k-1
			M = [i for i in 0:n-1 if A[i+1] == g]
			if isempty(M)
				W = 0; for i in 1:n-1 tc(Ds[i+1]) >= tc(Ds[W+1]) && (W = i) end
				C[g*w+1:g*w+w] = Z[W*w+1:W*w+w]; Ds[W+1] = -1.0
			else
				for f in 1:w C[g*w+f] = ssum(i -> Z[i*w+f] * u(i), M) / ssum(u, M) end
			end
		end
	end
	(C, A)
end
function Recipe.fit_kmeans(k, D::Prepared, n, c::Config, _)
	T = cluster(D.samples[1:n*D.features], D.features, k, c.kmeans_iterations, nothing)[1]
	tabled(append!(T, 0:length(T)÷max(D.features, 1)-1), PONearest, 1)
end
function Recipe.fit_knn(k, D::Prepared, n, _, x)
	require(k != 0 && k <= max(n - x, 0), "knn neighbor count is invalid")
	tabled([D.samples[1:n*D.features]; D.targets[1:n]], PONearest, x ? -k : k)
end
end

# ==== DATAA ====
@sec DATAA begin
# recipe.rs 15440-17124: Data API, directory samples, sample tables, JPEG/PNG, prepare. Budget 45,000. Parity: prepared samples, schema.
# The API section owns the data builder. Paths are Strings. Rust
# PathBuf order is per component (pk). Columns are 1-based, also in DATAB calls. DATAB contract: decode_tables(path, bytes) →
# Vector{Table}; zip_entries(bytes) → iterable of (name, bytes); zlib_inflate(bytes) → bytes; infer_feature/categories(t, col, rows);
# encode_feature(value, ::FeatureType, out) → Bool (appends to out); shuffle_rows(samples, targets, ids, features, source_rows, width) in place.
function Recipe.prepare(d::Data)
	d._prepared === nothing && (d._prepared = try prepare_data(d) catch e; e isa RecipeError ? e : rethrow() end)
	d._prepared isa RecipeError ? throw(d._prepared) : d._prepared
end
const TB = split("csv tsv txt data dat all-data jsonl json npz sqlite sqlite3 db h5 hdf5 xml")
const IM, DC = ("png", "jpg", "jpeg"), ("md", "html", "htm")
pk(p) = split(p, '/'; keepempty=false)
fname(p) = (c = pk(p); isempty(c) || c[end] == ".." ? nothing : String(c[end]))
_dot(n) = (i = findlast('.', n); i === nothing || i == 1 ? nothing : i)
ex(p) = (n = fname(p); n === nothing || (i = _dot(n)) === nothing ? "" : lowercase(n[i+1:end]))
stem(p) = (n = fname(p); n === nothing ? "" : (i = _dot(n)) === nothing ? n : n[1:i-1])
"Rust `rsplit_once('.')`."
rso(h) = (k = findlast('.', h); k === nothing ? nothing : (h[1:prevind(h, k)], h[k+1:end]))
"Rust `parse::<usize>()`."
pu(s) = (t = chopprefix(s, "+"); !isempty(t) && all(isdigit, t) ? tryparse(UInt64, t) : nothing)
const FR = r"^[+-]?(?:(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?|inf|infinity|nan)$"i
"Rust `parse::<f64>()`."
function pf(s)
	occursin(FR, s) || return nothing
	x = tryparse(Float64, s)
	# Keep the sign on an underflow to zero, and allow infinities on overflow.
	x === nothing ? ccall(:strtod, Cdouble, (Cstring, Ptr{Cstring}), String(s), C_NULL) : x
end
fw(f::FeatureType) = f.kind == :numeric ? 1 : f.kind == :categorical ? length(f.cats) : f.n
function io(f, m)
	try f() catch e
		c = e isa Base.IOError ? -e.code : e isa SystemError ? e.errnum : rethrow()
		err("$m: $(Libc.strerror(c)) (os error $c)")
	end
end
rw(f, m) = try f() catch e; e isa RecipeError ? err("$m: $(e.msg)") : rethrow() end
function cm(n, t, h, j)
	(n == h || n == "$(t.name).$h" || n == "col$j" || n == "$(t.name).col$j" || endswith(h, "." * n)) && return true
	x = rso(h); x !== nothing && pu(x[2]) !== nothing && (x[1] == n || endswith(x[1], "." * n))
end
target_column(t, n) = findfirst(j -> cm(n, t, t.headers[j], j), eachindex(t.headers))
function Recipe.resolve_path(p::AbstractString)
	c = pk(p)
	startswith(p, '/') || isempty(c) || c[1] != "~" || return joinpath(get(() -> err("home directory is absent"), ENV, "HOME"), join(c[2:end], '/'))
	String(p)
end
function cf(p, o)
	s = io(() -> (s = stat(p); s.ioerrno == 0 ? s : throw(Base.IOError("", s.ioerrno))), "cannot inspect $p")
	isfile(s) && return push!(o, p)
	for c in io(() -> readdir(p; join=true), "cannot read $p") cf(c, o) end
end
bc!(ts, r) = for t in ts
	c = length(t.rows); require(c != 0 && r % c == 0, "table $(fmts(t.name)) expected a nonzero row count dividing $r, received $c")
	c != r && (t.rows = t.rows[mod1.(1:r, c)])
end
"load_tables → (tables, sorted canonical paths)."
function lt(d, srcs)
	ps = String[]
	for s in srcs cf(resolve_path(s), ps) end
	ps = unique!(sort!([io(() -> realpath(p), "cannot resolve $p") for p in ps]; by=pk))
	fs = Tuple{String,Vector{UInt8}}[]
	for p in ps
		b = io(() -> read(p), "cannot read $p")
		if ex(p) == "zip" for (e, c) in rw(() -> zip_entries(b), "dataset $p") push!(fs, (joinpath(p, e), c)) end else push!(fs, (p, b)) end
	end
	g = Tuple{String,Table}[]
	for (p, b) in fs
		ex(p) in TB || continue
		for t in decode_tables(p, b) push!(g, (dirname(p), t)) end
	end
	t = ds(d, srcs, fs, g); t === nothing || return [t], ps
	ts = mp(mc(g, d._target), d._target, d._exclusions)
	require(!isempty(ts), "data source contains no supported table")
	if length(ts) > 1
		r = maximum(t -> length(t.rows), ts)
		require(r != 0 && all(t -> length(t.rows) == r, ts) || d._broadcast, "multiple tables require explicit .broadcast() alignment")
		d._broadcast && bc!(ts, r)
	end
	ts, ps
end
function u8e(b)
	e = BUNDLE.u8e(b)
	e === nothing && return nothing
	u, n = e
	n===nothing ? "incomplete utf-8 byte sequence from index $u" : "invalid utf-8 sequence of $n bytes from index $u"
end
stx(p, b) = (m = u8e(b); m === nothing || err("sample $p is not UTF-8: $m"); String(strip(c -> isspace(c) || c in "  ", String(copy(b)))))
iv(p, b) = string.(rw(() -> (ex(p) == "png" ? png_pixels : jpeg_pixels)(b), "image $p")[4])
vals(p, b) = ex(p) in IM ? iv(p, b) : [stx(p, b)]
"SampleTableBuilder::push into Table B."
function sp!(B, tg, p, b, l)
	v = vals(p, b)
	isempty(B.headers) && (B.headers = [length(v) == 1 ? ["content"] : ["pixel.$i" for i in 1:length(v)]; tg])
	require(length(v) + 1 == length(B.headers), "sample $p expected $(length(B.headers) - 1) values, received $(length(v))")
	push!(B.rows, push!(v, l))
end
"directory_samples → Table or nothing."
function ds(d, srcs, fs, g)
	length(srcs) == 1 && length(d._target) == 1 || return
	tg = d._target[1]
	any(x -> target_column(x[2], tg) !== nothing, g) && return
	ss = filter(x -> (e = ex(x[1]); e in TB || e in IM || e in DC), fs)
	isempty(ss) && return
	rt = io(() -> realpath(resolve_path(srcs[1])), "cannot resolve $(srcs[1])")
	B = Table(something(fname(rt), "data"), String[], Vector{String}[])
	if all(x -> dirname(x[1]) == rt, ss)
		sc = p -> (q = joinpath(dirname(p), stem(p) * ".label"); findfirst(x -> x[1] == q, fs))
		if all(x -> sc(x[1]) !== nothing, ss)
			for (p, b) in ss sp!(B, tg, p, b, stx(p, fs[sc(p)][2])) end
			return B
		end
		ls = [(k = findfirst("__", stem(p)); k === nothing ? nothing : stem(p)[1:k.start-1]) for (p, _) in ss]
		any(isnothing, ls) || length(ss) != length(fs) || length(Set(ls)) < 2 || (for ((p, b), l) in zip(ss, ls) sp!(B, tg, p, b, l) end; return B)
		return
	end
	all(x -> dirname(dirname(x[1])) == rt, ss) || return
	D = Dict{String,Vector{Tuple{String,Vector{UInt8}}}}()
	for x in ss
		k = fname(dirname(x[1])); k === nothing && err("sample directory of $(x[1]) is unreadable")
		push!(get!(() -> [], D, k), x)
	end
	length(D) < 2 && return
	ks = sort!(collect(keys(D))); V = [D[k] for k in ks]
	sg(k) = endswith(k, 's') && sizeof(k) > 1 ? chop(k) : k
	st = [sort!(unique(stem(p) for (p, _) in e)) for e in V]
	al = all(i -> st[i] == st[i+1], 1:length(st)-1); pt = any(k -> sg(k) == tg, ks); sa = tg in st[1]
	require(!(al && pt && sa), "target $(fmts(tg)) names both a paired directory and a per-sample file")
	if al && (sa || pt)
		cs = sa ? [(c, [e[findfirst(x -> stem(x[1]) == c, e)] for e in V]) for c in st[1]] : [(sg(k), sort(e; by=x -> stem(x[1]))) for (k, e) in zip(ks, V)]
		B.rows = [String[] for _ in 1:(sa ? length(V) : length(st[1]))]
		for (c, es) in cs
			w = nothing
			for (r, (p, b)) in enumerate(es)
				sa && ex(p) in IM && require(c != tg, "per-sample target files $(fmts(c)) hold images, not values")
				v = vals(p, b); w = something(w, length(v))
				require(w == length(v), "$(sa ? "" : "paired ")sample $p expected $w values, received $(length(v))")
				append!(B.rows[r], v)
			end
			w = something(w, 0); w == 1 ? push!(B.headers, c) : append!(B.headers, ["$c.$i" for i in 1:w])
		end
		return B
	end
	al && return
	for (k, e) in zip(ks, V), (p, b) in e sp!(B, tg, p, b, k) end
	B
end
# JPEG: baseline JFIF, Huffman, libjpeg islow IDCT and fixed-point YCbCr.
const ZZ = (v = Int[]; for s in 0:14, i in (iseven(s) ? (min(s, 7):-1:max(0, s - 7)) : (max(0, s - 7):min(s, 7))) push!(v, 7i + s + 1) end; v)
mutable struct En; b::Vector{UInt8}; p::Int; v::Int; c::Int end
function bit(e::En)
	if e.c == 0
		e.p > length(e.b) && err("JPEG entropy data is truncated")
		x = e.b[e.p]; e.p += 1
		if x == 0xff
			e.p > length(e.b) && err("JPEG entropy data is truncated")
			require(e.b[e.p] == 0, "JPEG marker interrupts entropy data"); e.p += 1
		end
		e.v, e.c = x, 8
	end
	e.c -= 1; e.v >> e.c & 1
end
rcv(e, l) = (v = 0; for _ in 1:l v = v << 1 | bit(e) end; v)
function hd(e, (n, s))
	c = f = i = 0
	for l in 1:16
		c = c << 1 | bit(e); k = Int(n[l])
		c < f + k && return Int(s[i+c-f+1])
		i += k; f = (f + k) << 1
	end
	err("JPEG Huffman code is invalid")
end
ext(v, l) = l != 0 && v < 1 << (l - 1) ? v - (1 << l) + 1 : v
function i8(x)
	z1 = (x[3] + x[7]) * 4433; a2 = z1 - x[7] * 15137; a3 = z1 + x[3] * 6270
	a0, a1 = (x[1] + x[5]) << 13, (x[1] - x[5]) << 13
	t10, t13, t11, t12 = a0 + a3, a0 - a3, a1 + a2, a1 - a2
	o0, o1, o2, o3 = x[8], x[6], x[4], x[2]
	z3, z4 = o0 + o2, o1 + o3; z5 = (z3 + z4) * 9633
	z1, z2 = (o0 + o3) * -7373, (o1 + o2) * -20995; z3 = z3 * -16069 + z5; z4 = z4 * -3196 + z5
	t0, t1, t2, t3 = o0 * 2446 + (z1 + z3), o1 * 16819 + (z2 + z4), o2 * 25172 + (z2 + z3), o3 * 12299 + (z1 + z4)
	(t10 + t3, t11 + t2, t12 + t1, t13 + t0, t13 - t0, t12 - t1, t11 - t2, t10 - t3)
end
function idct(B, q)
	W = zeros(Int, 64)
	for c in 1:8
		x = [B[r+c] * Int(q[r+c]) for r in 0:8:56]
		W[c:8:64] .= all(iszero, x[2:8]) ? fill(x[1] << 2, 8) : [(y + 1024) >> 11 for y in i8(x)]
	end
	[UInt8(clamp(((y + 131072) >> 18) + 128, 0, 255)) for r in 0:8:56 for y in i8(W[r+1:r+8])]
end
fx(v) = trunc(Int, v * 65536 + 0.5)
cl(v) = UInt8(clamp(v, 0, 255))
function jpeg_pixels(b::Vector{UInt8})
	tr() = err("JPEG stream is truncated")
	require(length(b) >= 2 && b[1] == 0xff && b[2] == 0xd8, "JPEG signature is absent")
	Q = [zeros(UInt16, 64) for _ in 1:4]; H = Any[nothing for _ in 1:2, _ in 1:4]; fr = sc = nothing; ri, o = 0, 2
	while true
		require(get(b, o + 1, 0x00) == 0xff, "JPEG marker is invalid")
		o + 4 <= length(b) || tr()
		m = b[o+2]; L = Int(b[o+3]) << 8 | b[o+4]
		L >= 2 && o + 2 + L <= length(b) || tr()
		y = b[o+5:o+2+L]
		if m == 0xdb
			i = 0
			while i < length(y)
				require(y[i+1] >> 4 == 0 && y[i+1] & 15 < 4, "JPEG quantization table is unsupported")
				i + 65 <= length(y) || tr()
				Q[y[i+1]&15+1][ZZ] = y[i+2:i+65]; i += 65
			end
		elseif m == 0xc4
			i = 0
			while i < length(y)
				c, t = y[i+1] >> 4, y[i+1] & 15
				require(c < 2 && t < 4, "JPEG Huffman table is unsupported")
				i + 17 <= length(y) || tr(); n = y[i+2:i+17]; s = sum(Int, n)
				i + 17 + s <= length(y) || tr(); H[c+1, t+1] = (n, y[i+18:i+17+s]); i += 17 + s
			end
		elseif m == 0xc0
			h, w, nc = Int(y[2]) << 8 | y[3], Int(y[4]) << 8 | y[5], Int(y[6])
			require(y[1] == 8, "JPEG precision is unsupported")
			require(nc in (1, 3), "JPEG component count $nc is unsupported")
			fr = (w, h, [(require(y[8+3k] == 0x11, "JPEG chroma subsampling is unsupported"); Int(y[9+3k])) for k in 0:nc-1])
		elseif 0xc1 <= m <= 0xcf && m ∉ (0xc8, 0xcc)
			err("JPEG frame type 0x$(string(m; base=16)) is unsupported")
		elseif m == 0xdd
			ri = Int(y[1]) << 8 | y[2]
		elseif m == 0xda
			sc = ([(Int(y[3+2k] >> 4), Int(y[3+2k] & 15)) for k in 0:Int(y[1])-1], o + 2 + L)
			break
		end
		o += 2 + L
	end
	st, p = sc
	fr === nothing && err("JPEG frame header is absent")
	w, h, ly = fr; nc = length(ly)
	require(length(st) == nc, "JPEG scan does not cover the frame components")
	bx, by = cld(w, 8), cld(h, 8); P = [zeros(UInt8, bx * by * 64) for _ in 1:nc]
	e = En(b, p + 1, 0, 0); pr = zeros(Int, nc); u = 0
	for yy in 0:by-1, xx in 0:bx-1
		if ri != 0 && u == ri
			e.c = 0
			require(get(b, e.p, 0x00) == 0xff && 0xd0 <= get(b, e.p + 1, 0x00) <= 0xd7, "JPEG restart marker is absent")
			e.p += 2; pr .= 0; u = 0
		end
		for k in 1:nc
			dt, at = st[k]
			dc = H[1, dt+1]; dc === nothing && err("JPEG DC table is absent")
			ac = H[2, at+1]; ac === nothing && err("JPEG AC table is absent")
			B = zeros(Int, 64); l = hd(e, dc); pr[k] += ext(rcv(e, l), l); B[1] = pr[k]; i = 1
			while i < 64
				s = hd(e, ac); l = s & 15
				l == 0 && (s >> 4 == 15 ? (i += 16; continue) : break)
				i += s >> 4; require(i < 64, "JPEG coefficient index overflows")
				B[ZZ[i+1]] = ext(rcv(e, l), l); i += 1
			end
			D = idct(B, Q[ly[k]+1])
			for r in 0:7 P[k][(yy*8+r)*bx*8+xx*8 .+ (1:8)] = D[r*8+1:r*8+8] end
		end
		u += 1
	end
	px = zeros(UInt8, w * h * nc)
	for r in 0:h-1, c in 0:w-1
		i = r * bx * 8 + c + 1
		if nc == 1
			px[r*w+c+1] = P[1][i]
		else
			Y, cb, cr = Int(P[1][i]), Int(P[2][i]) - 128, Int(P[3][i]) - 128; q = (r * w + c) * 3
			px[q+1] = cl(Y + ((fx(1.402) * cr + 32768) >> 16))
			px[q+2] = cl(Y + ((-fx(0.34414) * cb - fx(0.71414) * cr + 32768) >> 16))
			px[q+3] = cl(Y + ((fx(1.772) * cb + 32768) >> 16))
		end
	end
	(w, h, nc, px)
end
u32(b, i) = Int(b[i]) << 24 | Int(b[i+1]) << 16 | Int(b[i+2]) << 8 | b[i+3]
pa(a, u, d) = (p = Int(a) + u - d; (x, y, z) = (abs(p - a), abs(p - u), abs(p - d)); x <= y && x <= z ? a : y <= z ? u : d)
function png_pixels(b::Vector{UInt8})
	require(length(b) >= 8 && b[1:8] == b"\x89PNG\r\n\x1a\n", "PNG signature is absent")
	o, hd, z = 8, nothing, UInt8[]
	while o + 8 <= length(b)
		L = u32(b, o + 1); k = String(b[o+5:o+8])
		o + 8 + L <= length(b) || err("PNG chunk is truncated")
		y = b[o+9:o+8+L]
		if k == "IHDR"
			require(L == 13, "PNG header has the wrong size")
			require(y[9] == 8, "PNG bit depth $(y[9]) is unsupported"); require(y[13] == 0, "PNG interlacing is unsupported")
			hd = (u32(y, 1), u32(y, 5), y[10] == 0 ? 1 : y[10] == 2 ? 3 : err("PNG color type $(y[10]) is unsupported"))
		elseif k == "IDAT"
			append!(z, y)
		elseif k == "IEND"
			break
		end
		o += 12 + L
	end
	hd === nothing && err("PNG header is absent")
	w, h, ch = hd; raw = zlib_inflate(z); s = checked_mul(w, ch, "PNG scanline")
	require(length(raw) == checked_mul(h, s + 1, "PNG image"), "PNG data has the wrong size")
	px = zeros(UInt8, h * s)
	for r in 0:h-1
		f = raw[r*(s+1)+1]
		for c in 0:s-1
			a = c >= ch ? px[r*s+c-ch+1] : 0x00; u = r > 0 ? px[(r-1)*s+c+1] : 0x00; d = r > 0 && c >= ch ? px[(r-1)*s+c-ch+1] : 0x00
			px[r*s+c+1] = raw[r*(s+1)+c+2] + (f == 0 ? 0x00 : f == 1 ? a : f == 2 ? u : f == 3 ? UInt8((Int(a) + u) >> 1) : f == 4 ? pa(a, u, d) : err("PNG filter $f is unsupported"))
		end
	end
	(w, h, ch, px)
end
tv(z, c) = z === nothing ? nothing : (q = pf(z); q === nothing && (k = findfirst(==(z), c); q = k === nothing ? nothing : k - 1.0); q !== nothing && isfinite(q) ? q : nothing)
function Recipe.prepare_data(d::Data)
	ts, ss = lt(d, d._sources); sr = isempty(ts) ? 0 : length(ts[1].rows)
	if !isempty(d._tests)
		te, tp = lt(d, d._tests)
		require(!any(in(tp), ss), "training and test data must use separate files")
		require(length(ts) == length(te), "test data table count differs from training data")
		for (t, u) in zip(ts, te)
			require(t.headers == u.headers, "test table $(fmts(u.name)) differs from training table $(fmts(t.name))")
			append!(t.rows, u.rows)
		end
	end
	d._autoregressive && (require(isempty(d._tests), "autoregressive test data is unsupported"); return par(d, ts))
	sel = Tuple{Int,Int}[]
	for n in d._target
		ms = [(i, j) for (i, t) in enumerate(ts) for (j, h) in enumerate(t.headers) if cm(n, t, h, j)]
		length(ms) == 1 || require(!isempty(ms) && all(((i, j),) -> (x = rso(ts[i].headers[j]); x !== nothing && x[1] == n && pu(x[2]) !== nothing), ms),
			"target $(fmts(n)) must identify exactly one feature or a numbered group")
		append!(sel, ms)
	end
	rc = length(ts[isempty(sel) ? 1 : sel[1][1]].rows)
	for t in ts require(length(t.rows) == rc, "table $(fmts(t.name)) expected $rc positionally aligned rows, received $(length(t.rows))") end
	cs = Tuple{Int,Int,FeatureType}[]
	for (i, t) in enumerate(ts), (j, h) in enumerate(t.headers)
		(i, j) in sel || any(n -> cm(n, t, h, j), d._exclusions) || push!(cs, (i, j, infer_feature(t, j, sr)))
	end
	nf = sum(c -> fw(c[3]), cs; init=0); sw = Dict{UInt64,Int}()
	rep = all(cs) do (i, j, f)
		x = rso(ts[i].headers[j]); r = x === nothing ? nothing : pu(x[2])
		r !== nothing && (sw[r] = get(sw, r, 0) + fw(f); true)
	end
	w1 = get(sw, UInt64(1), 0)
	sq = rep && length(sw) > 1 && sort!(collect(keys(sw))) == 1:length(sw) && all(==(w1), values(sw)) ? Shape(w1, length(sw)) : nothing
	require(nf != 0, "dataset has no training features")
	tc = [categories(ts[i], j, sr) for (i, j) in sel]
	ca = any(((i, j),) -> any(r -> j <= length(r) && !isempty(r[j]) && pf(r[j]) === nothing, first(ts[i].rows, sr)), sel)
	tw = max(length(sel), 1); S, T = Float64[], Float64[]; so = 0; mi = zeros(Int, length(cs))
	for r in 1:rc
		r - 1 == sr && (so = length(T) ÷ tw)
		e = Float64[]
		all(((i, j, f),) -> (x = ts[i].rows[r]; j <= length(x) && encode_feature(x[j], f, e)), cs) || continue
		sq === nothing || (e = [e[p*sq.channels+c] for c in 1:sq.channels for p in 0:sq.length-1])
		if isempty(sel)
			push!(T, 0.0)
		else
			y = [tv(get(ts[i].rows[r], j, nothing), c) for ((i, j), c) in zip(sel, tc)]
			any(isnothing, y) && continue
			append!(T, y)
		end
		append!(S, e)
		for (k, (i, j, _)) in enumerate(cs) mi[k] += isempty(ts[i].rows[r][j]) end
	end
	sr == rc && (so = length(T) ÷ tw)
	for (k, (i, j, _)) in enumerate(cs)
		mi[k] == 0 && continue
		pc = mi[k] * 100.0 / rc
		println(stderr, "imputed $(ts[i].name).$(ts[i].headers[j]): $(fmtp(pc, max(4, rs(Int, fmax(ceil(-llog10(pc)), 0.0)))))%")
	end
	fin(d, S, T, tw, so, nf, sq, ca, DataSchema([[("feature", "$(fw(f)) $(ts[i].name).$(ts[i].headers[j])") for (i, j, f) in cs]; [("target", t) for t in d._target]]))
end
fmtc(c) = "'" * (c == '\'' ? "\\'" : c in "\t\n\r\0\\" ? fmts(string(c))[2:end-1] :
	c == ' ' || isprint(c) && !isspace(c) && Base.Unicode.category_abbrev(c) ∉ ("Mn", "Me") ? string(c) : "\\u{$(string(UInt32(c); base=16))}") * "'"
"prepare_autoregression."
function par(d, ts)
	Z = Vector{Int}[]
	for t in ts, j in eachindex(t.headers)
		infer_feature(t, j, length(t.rows)).kind == :numeric && continue
		for (r, x) in enumerate(t.rows)
			c = [(k = findfirst(==(h), CHAR_IDS); k === nothing ? err("unsupported character $(fmtc(h)) in row $r") : k - 1) for h in get(x, j, "")]
			isempty(c) || push!(Z, c)
		end
	end
	L = maximum(s -> length(s) - 1, Z; init=0)
	require(L > 0, "autoregression requires a string containing at least two characters")
	nf = checked_mul(length(CHAR_IDS), L, "autoregression input width"); S, T = Float64[], Float64[]
	for s in Z, p in 1:length(s)-1
		x = zeros(nf); for q in 1:p x[s[q]*L+q] = 1.0 end
		append!(S, x); push!(T, s[p+1])
	end
	fin(d, S, T, 1, length(T), nf, Shape(length(CHAR_IDS), L), true, DataSchema([("character", "U+" * uppercase(string(UInt32(c); base=16, pad=4))) for c in CHAR_IDS]))
end
fnv(h, x) = (h ⊻ x) * 0x00000100000001b3
"finish_prepared."
function fin(d, S, T, tw, sr, nf, sq, ca, sch)
	require(tw != 0 && length(T) % tw == 0, "target vector width does not divide the target buffer")
	n = length(T) ÷ tw
	require(sr != 0 && sr <= n, "dataset has no complete training rows")
	oc = Dict{UInt64,UInt64}()
	ids = map(0:n-1) do r
		h = 0xcbf29ce484222325
		for v in [S[r*nf+1:r*nf+nf]; T[r*tw+1]], k in 0:8:56 h = fnv(h, reinterpret(UInt64, v) >> k & 0xff) end
		for v in T[r*tw+2:r*tw+tw] h = fnv(h, reinterpret(UInt64, v)) end
		o = oc[h] = haskey(oc, h) ? oc[h] + 1 : UInt64(0)
		for k in 0:8:56 h = fnv(h, o >> k & 0xff) end
		h
	end
	shuffle_rows(S, T, ids, nf, sr, tw)
	mu, sc = d._normalize ? nrm!(S, nf, max(0, rs(Int, floor(sr * d._split)))) : (replace!(x -> isfinite(x) ? x : 0.0, S); (Float64[], Float64[]))
	Prepared(S, T, tw, n, sr, nf, sch, sq, ca, mu, sc, ids, PredictorProgram[])
end
"normalize_samples: z-score each column over the first ft rows."
function nrm!(S, nf, ft)
	require(ft != 0, "split must retain normalization rows")
	ep = number("normalization epsilon", MT["normalization-epsilon"]); mu, sc = Float64[], Float64[]
	for c in 1:nf
		v = filter(isfinite, [S[r*nf+c] for r in 0:ft-1]); k = max(length(v), 1); m = ssum(v) / k
		s = sqrt(ssum(x -> abs2(x - m), v) / k + ep)
		for i in c:nf:length(S) S[i] = ((isfinite(S[i]) ? S[i] : m) - m) / s end
		push!(mu, m); push!(sc, s)
	end
	mu, sc
end
"merge_captures: per-directory groups; one-row target tables make each directory one capture row."
function mc(g, tg)
	D = Dict{String,Vector{Table}}()
	for (p, t) in g push!(get!(() -> Table[], D, p), t) end
	G = [D[k] for k in sort!(collect(keys(D)); by=pk)]
	va(C) = length(C) > 1 && all(x -> (f = filter(t -> target_column(t, x) !== nothing, C); length(f) == 1 && length(f[1].rows) == 1), tg)
	if isempty(tg) || !any(va, G)
		for C in G any(t -> t.headers != C[1].headers, C) && bc!(C, maximum(t -> length(t.rows), C)) end
		return Table[t for C in G for t in C]
	end
	filter!(C -> all(t -> !isempty(t.rows), C), G)
	require(!isempty(G), "data source contains no usable captures")
	for C in G sort!(C; by=t -> (join(t.headers, '\0'), length(t.rows))) end
	sc = [(t.headers, length(t.rows)) for t in G[1]]
	for (ci, C) in enumerate(G)
		require(length(C) == length(sc), "capture $(ci-1) expected $(length(sc)) tables, received $(length(C))")
		for (ti, (t, (h, n))) in enumerate(zip(C, sc))
			require(t.headers == h && length(t.rows) == n, "capture $(ci-1) table $(ti-1) expected $(length(h)) columns and $n rows, received $(length(t.headers)) columns and $(length(t.rows)) rows")
		end
	end
	H = String[]
	for (k, t) in enumerate(G[1]), r in 1:length(t.rows), h in t.headers
		n = all(C -> C[k].name == t.name, G) ? t.name : "table$k"
		push!(H, h in tg ? h : length(t.rows) == 1 ? "$n.$h" : "$n.$h.$r")
	end
	[Table("data", H, map(C -> (x = String[v for t in C for w in t.rows for v in w]; require(length(x) == length(H), "capture value width differs"); x), G))]
end
"merge_partitions: tables that all hold every target stack into one union table."
function mp(ts, tg, xs)
	(isempty(tg) || any(t -> '.' in t, tg)) && return ts
	M = [i for (i, t) in enumerate(ts) if all(x -> target_column(t, x) !== nothing, tg)]
	length(M) < 2 && return ts
	H = String[]; for i in M, h in ts[i].headers h in H || push!(H, h) end
	U = Table("data", H, [])
	for i in M, (j, h) in enumerate(H)
		require(any(n -> cm(n, U, h, j), [tg; xs]) || h in ts[i].headers, "feature $(fmts(h)) is absent from partition $(fmts(ts[i].name))")
	end
	R = Vector{String}[]
	for i in M
		ix = [findfirst(==(h), H) for h in ts[i].headers]
		for w in ts[i].rows m = fill("", length(H)); m[ix[1:length(w)]] = w; push!(R, m) end
	end
	[Table("data", H, R)]
end
end

# ==== DATAB ====
@sec DATAB begin
const D = Recipe.DATAA
name_of(path) = something(D.stem(path),"data")
function records(bytes, sep)
	rows, row, field = Vector{String}[], String[], IOBuffer()
	quoted = false
	i, blank = 1, 0
	function finish!()
		s = String(take!(field))
		require(isvalid(s), "feature is not UTF-8")
		s
	end
	while i <= length(bytes)
		c = bytes[i]
		if c == 0x22
			if quoted && get(bytes,i+1,0) == 0x22
				write(field,c)
				i += 1
			else
				quoted = !quoted
			end
		elseif c == sep && !quoted
			push!(row,finish!())
		elseif c == 0x0a && !quoted
			push!(row,rstrip(finish!(),'\r'))
			if any(!isempty,row)
				push!(rows,row)
			else
				blank += 1
			end
			row = String[]
		else
			write(field,c)
		end
		i += 1
	end
	require(!quoted,"unterminated quoted feature")
	if position(field)>0 || !isempty(row)
		push!(rows,push!(row,finish!()))
	end
	rows, blank
end
function Recipe.parse_table(path, bytes)
	width, rows, blank = 0, Vector{String}[], 0
	for sep in (0x09,0x3b,0x2c)
		x, b = records(bytes, sep)
		n = isempty(x) ? 0 : length(first(x))
		rect = all(r -> length(r)==n,x) ? n : 0
		if rect >= width
			width, rows, blank = rect, x, b
		end
	end
	require(!isempty(rows),"dataset $path is empty")
	h = first(rows)
	if length(rows)==1 || all(x->D.pf(x)!==nothing,h)
		h = [i==length(h) ? "target" : "col$i" for i in eachindex(h)]
	else
		popfirst!(rows)
	end
	bad = count(r->length(r)!=length(h),rows)
	require(bad==0,"dataset $path has $bad rows differing from the expected $(length(h)) fields")
	Table(name_of(path),h,rows), blank
end
values_at(t,j,n) = [r[j] for r in Iterators.take(t.rows,n) if j<=length(r) && !isempty(r[j])]
Recipe.categories(t,j,n) = sort!(unique(values_at(t,j,n)))
function Recipe.infer_feature(t,j,n)
	v = values_at(t,j,n)
	!isempty(v) && all(x->D.pf(x)!==nothing,v) && return FeatureType(:numeric,String[],0)
	c = sort!(unique(v))
	length(c) / max(1,length(v)) <= MT["categorical-ratio"] ?
		FeatureType(:categorical,c,0) : FeatureType(:text,String[],maximum(ncodeunits,v;init=0))
end
function Recipe.encode_feature(v,f,o)
	if isempty(v)
		append!(o,Iterators.repeated(NaN,D.fw(f)))
		return true
	elseif f.kind == :numeric
		x = D.pf(v)
		x === nothing && return false
		push!(o,x)
		return isfinite(x)
	elseif f.kind == :categorical
		j = findfirst(==(v),f.cats)
		append!(o,(Float64(k == j) for k in eachindex(f.cats)))
		return j !== nothing
	end
	b = codeunits(v)
	for k in 1:f.n
		push!(o,k<=length(b) ? b[k] : 0)
	end
	length(b) <= f.n
end
function Recipe.shuffle_rows(x,y,id,features,sources,width)
	seed = UInt64(MT["random-seed"])
	rows = length(y)÷width
	for (lo,hi) in ((1,sources),(sources+1,rows))
		for i in hi:-1:lo+1
			seed = seed * 0x5851f42d4c957f2d + 0x14057b7ef767814f
			j = lo + Int(seed % UInt64(i-lo+1))
			id[i], id[j] = id[j], id[i]
			for (data,n) in ((x,features),(y,width)), k in 1:n
				a, b = (i-1)*n+k, (j-1)*n+k
				data[a], data[b] = data[b], data[a]
			end
		end
	end
	nothing
end

# Binary offsets follow the on-disk formats and start at zero.
function span(b,p,n,why)
	require(0<=p<=length(b) && 0<=n<=length(b)-p,why)
	@view b[p+1:p+n]
end
function unsigned_at(b,p,n,why; be=false)
	v = UInt64(0)
	x = span(b,p,n,why)
	for i in 1:n
		v = (v << 8) | x[be ? i : n+1-i]
	end
	v
end
le(b,p,n,why) = Int(unsigned_at(b,p,n,why))
mutable struct BitStream{A}
	b::A
	pos::Int
end
const TRUNC = "DEFLATE stream is truncated"
function takebits(s,n)
	require(s.pos+n <= 8*length(s.b), TRUNC)
	v = 0
	for i in 0:n-1
		v |= Int((s.b[(s.pos>>3)+1] >> (s.pos&7)) & 1) << i
		s.pos += 1
	end
	v
end
function huffman(lengths)
	counts = zeros(Int,15)
	symbols = Int[]
	for w in lengths
		0 <= w <= 15 || err("DEFLATE code length exceeds 15")
		w==0 || (counts[w] += 1)
	end
	for w in 1:15, j in eachindex(lengths)
		lengths[j]==w && push!(symbols,j-1)
	end
	counts, symbols
end
function symbol(h,s)
	counts, symbols = h
	code = base = offset = 0
	for n in counts
		code |= takebits(s,1)
		code < base+n && return symbols[offset+code-base+1]
		offset += n
		base = (base+n)<<1
		code <<= 1
	end
	err("DEFLATE code is invalid")
end
const FIXED = (huffman([fill(8,144);fill(9,112);fill(7,24);fill(8,8)]),huffman(fill(5,30)))
const ORDER = (16,17,18,0,8,7,9,6,10,5,11,4,12,3,13,2,14,1,15)
function dynamic_codes(s)
	nl, nd, nc = takebits(s,5)+257, takebits(s,5)+1, takebits(s,4)+4
	tab = zeros(Int,19)
	for i in 1:nc
		tab[ORDER[i]+1] = takebits(s,3)
	end
	codes = huffman(tab)
	t = zeros(Int,nl+nd)
	i = 1
	while i<=length(t)
		x = symbol(codes,s)
		if x == 16
			i > 1 || err("DEFLATE repeat has no previous length")
			n = takebits(s,2)+3
			i+n-1 <= length(t) || err("DEFLATE code lengths overflow")
			fill!(@view(t[i:i+n-1]),t[i-1])
			i += n
		elseif x == 17
			i += takebits(s,3)+3
		elseif x == 18
			i += takebits(s,7)+11
		else
			t[i] = x
			i += 1
		end
	end
	huffman(t[1:nl]),huffman(t[nl+1:end])
end
const LEN = (3,4,5,6,7,8,9,10,11,13,15,17,19,23,27,31,35,43,51,59,67,83,99,115,131,163,195,227,258)
const DIST = (1,2,3,4,5,7,9,13,17,25,33,49,65,97,129,193,257,385,513,769,1025,1537,2049,3073,4097,6145,8193,12289,16385,24577)
function Recipe.inflate(b)
	s = BitStream(b,0)
	o = UInt8[]
	while true
		final, kind = takebits(s,1), takebits(s,2)
		if kind == 0
			p = cld(s.pos,8)
			n = le(b,p,2,TRUNC)
			append!(o,span(b,p+4,n,TRUNC))
			s.pos = (p+4+n)*8
		elseif kind == 1 || kind == 2
			lits, dists = kind==1 ? FIXED : dynamic_codes(s)
			while true
				c = symbol(lits,s)
				if c < 256
					push!(o,c)
				elseif c==256
					break
				else
					j = c-257
					j < length(LEN) || err("DEFLATE length code is invalid")
					n = LEN[j+1] + takebits(s,j==28 ? 0 : max(0,(j>>2)-1))
					k = symbol(dists,s)
					k < length(DIST) || err("DEFLATE distance code is invalid")
					d = DIST[k+1] + takebits(s,max(0,(k>>1)-1))
					d <= length(o) || err("DEFLATE distance exceeds output")
					for _ in 1:n
						push!(o,o[end-d+1])
					end
				end
			end
		else
			err("DEFLATE block type is invalid")
		end
		final==1 && return o
	end
end
function Recipe.zlib_inflate(b)
	require(length(b)>6 && b[1]&15==8 && (Int(b[1])<<8 | b[2])%31==0 && b[2]&32==0, "zlib header is invalid")
	o = inflate(@view b[3:end-4])
	low, high = 1,0
	for c in o
		low = (low+c)%65521
		high = (high+low)%65521
	end
	(high<<16 | low) == unsigned_at(b,length(b)-4,4,TRUNC;be=true) || err("zlib checksum mismatch")
	o
end

function utftext(b,what)
	msg = D.u8e(b)
	msg===nothing || err("$what is not UTF-8: $msg")
	String(collect(b))
end
const ZIP_TRUNC = "ZIP archive is truncated"
function Recipe.zip_entries(b)
	lastpos = length(b)-22
	lastpos>=0 || err(ZIP_TRUNC)
	j = lastpos
	while j>=max(0,lastpos-65535) && le(b,j,4,ZIP_TRUNC)!=0x06054b50
		j -= 1
	end
	j>=max(0,lastpos-65535) || err("ZIP end of central directory is absent")
	L(p,n=2) = le(b,p,n,ZIP_TRUNC)
	p = L(j+16,4)
	entries = Tuple{String,Vector{UInt8}}[]
	for _ in 1:L(j+10)
		why = "ZIP central directory entry is invalid"
		le(b,p,4,why)==0x02014b50 || err(why)
		method, n, nl, extra, comment = L(p+10),L(p+24,4),L(p+28),L(p+30),L(p+32)
		q = L(p+42,4)
		name = utftext(span(b,p+46,nl,ZIP_TRUNC),"ZIP entry name")
		why = "ZIP local header is invalid"
		le(b,q,4,why)==0x04034b50 || err(why)
		start = q+30+L(q+26)+L(q+28)
		method==0 || err("ZIP entry $(fmts(name)) uses unsupported compression method $method")
		x = span(b,start,n,"ZIP entry $(fmts(name)) is truncated")
		endswith(name,'/') || push!(entries,(name,collect(x)))
		p += 46+nl+extra+comment
	end
	isempty(entries) && err("ZIP archive has no entries")
	entries
end
const Col = Tuple{String,Int,Vector{Float64}}
function columns(name, values, n, width)
	Col[(width==1 ? name : "$name.$i", n, values[i:width:end]) for i in 1:width]
end
function array_table(name,c)
	isempty(c) && err("array source has no columns")
	n = c[1][2]
	for (h,m,_) in c
		m == n || err("array column $(fmts(h)) expected $n rows, received $m")
	end
	Table(name,first.(c),[[fmtd(x[3][i]) for x in c] for i in 1:n])
end
signedword(x,n) = reinterpret(Int64,x << (64-8n)) >> (64-8n)
function scalar(x,n,k)
	if k=='f'
		return n==4 ? Float64(reinterpret(Float32,x % UInt32)) : reinterpret(Float64,x)
	end
	k=='i' ? Float64(signedword(x,n)) : Float64(x)
end
function npy_columns(name,b)
	require(length(b)>=6 && b[1:6]==UInt8[147,78,85,77,80,89],"NPY magic is absent")
	v = get(b,7,0)
	v in (1,2,3) || err("NPY header is invalid")
	i = v==1 ? 10 : 12
	n = le(b,8,i-8,"NPY header is invalid")
	h = utftext(span(b,i,n,"NPY header is truncated"),"NPY header")
	a = match(r"'descr'\s*:\s*'([^']*)'",h)
	a===nothing && err("NPY descr is absent")
	descr = a[1]
	occursin(r"'fortran_order'\s*:\s*False",h) || err("NPY fortran order is unsupported")
	a = match(r"'shape'\s*:\s*\(([^)]*)\)",h)
	a===nothing && err("NPY shape is absent")
	shape = Int[]
	for s in strip.(split(a[1],','))
		isempty(s) && continue
		k = D.pu(s)
		k===nothing && err("invalid NPY dimension: invalid digit found in string")
		k <= typemax(Int) || err("invalid NPY dimension: number too large to fit in target type")
		push!(shape,k)
	end
	rows = get(shape,1,1)
	width = max(1,foldl((x,y)->checked_mul(x,y,"NPY elements"),Iterators.drop(shape,1);init=1))
	why = "NPY dtype $(fmts(descr)) is unsupported"
	k = last(descr,2)
	k in ("f4","f8","i1","i2","i4","i8","u1","u2","u4","u8") || err(why)
	e = last(k)-'0'
	(first(descr) in ('<','|') || e==1) || err(why)
	nv = checked_mul(rows,width,"NPY elements")
	data = span(b,i+n,checked_mul(nv,e,"NPY elements"),"NPY data is truncated")
	decoded = [scalar(unsigned_at(data,p*e,e,why), e,first(k)) for p in 0:nv-1]
	columns(name,decoded,rows,width)
end

# JSON and XML share an ordered list of fields. A repeated key keeps its final value.
const Fields = Vector{Pair{String,Any}}
function records_table(name,records)
	headers, indices = String[], Dict{String,Int}()
	for r in records
		r isa Fields || err("JSON record is not an object")
		for (key,_) in r
			haskey(indices,key) && continue
			push!(headers,key)
			indices[key] = length(headers)
		end
	end
	isempty(headers) && err("JSON records have no fields")
	rows = Vector{String}[]
	for fields in records
		row = fill("",length(headers))
		for (key,v) in fields
			v isa AbstractString || err("JSON record field $(fmts(key)) is not a scalar")
			row[indices[key]] = v
		end
		push!(rows,row)
	end
	Table(name, headers, rows)
end
cut(s,p,why) = startswith(s,p) ? chopprefix(s,p) : err(why)
const ESCAPES = Dict('"'=>'"', '\\'=>'\\', '/'=>'/', 'b'=>'\b', 'f'=>'\f', 'n'=>'\n', 'r'=>'\r', 't'=>'\t')
function unicode_unit(s,i)
	v = 0
	for _ in 1:4
		i <= ncodeunits(s) || err("JSON unicode escape is truncated")
		c = s[i]
		isxdigit(c) || err("invalid JSON unicode escape: invalid digit found in string")
		v = 16v + (isdigit(c) ? c-'0' : lowercase(c)-'a'+10)
		i = nextind(s,i)
	end
	v, i
end
function json_string(s)
	startswith(s,'"') || err("JSON expects a string")
	i = 2
	o = IOBuffer()
	while i<=ncodeunits(s)
		c = s[i]
		i = nextind(s,i)
		c=='"' && return String(take!(o)),SubString(s,i)
		if c=='\\'
			i<=ncodeunits(s) || err("invalid JSON escape")
			c = s[i]
			i = nextind(s,i)
			if c=='u'
				v,i = unicode_unit(s,i)
				if 0xd800<=v<=0xdbff
					msg = "JSON high surrogate expects a paired low surrogate"
					startswith(SubString(s,i),"\\u") || err(msg)
					low,i = unicode_unit(s,i+2)
					0xdc00<=low<=0xdfff || err(msg)
					v = 65536+((v-55296)<<10)+low-56320
				elseif 0xdc00<=v<=0xdfff
					err("JSON low surrogate 0x$(string(v,base=16)) has no preceding high surrogate")
				end
				c = Char(v)
			else
				c = get(ESCAPES,c,nothing)
				c===nothing && err("invalid JSON escape")
			end
		end
		print(o,c)
	end
	err("JSON string is unterminated")
end
function json_value(s)
	s = lstrip(s)
	isempty(s) && err("invalid JSON value")
	c = first(s)
	c=='"' && return json_string(s)
	for lit in ("null","true","false")
		if c == first(lit)
			return lit=="null" ? "" : lit, cut(s,lit,"invalid JSON literal")
		end
	end
	if c in ('[','{')
		object = c=='{'
		lastchar = object ? '}' : ']'
		items = object ? Fields() : Any[]
		t = lstrip(SubString(s,2))
		while !startswith(t,lastchar)
			if !isempty(items)
				t = lstrip(cut(t,",",object ? "JSON object expects a comma" : "JSON array expects a comma"))
			end
			if object
				key,t = json_string(t)
				t = cut(lstrip(t),":","JSON object expects a colon")
			end
			value,t = json_value(t)
			push!(items,object ? (key=>value) : value)
			t = lstrip(t)
		end
		return items, SubString(t,2)
	end
	if c=='-' || '0'<=c<='9'
		number = match(r"^[-+0-9.eE]+",s).match
		D.pf(number)===nothing && err("invalid JSON number $(fmts(number)): invalid float literal")
		return String(number), SubString(s,ncodeunits(number)+1)
	end
	err("invalid JSON value")
end
function json_records(s,lines)
	if !lines
		startswith(lstrip(s),'[') || err("JSON records expect a top-level array")
		rows,t = json_value(s)
		isempty(strip(t)) || err("JSON records have trailing content")
		return rows
	end
	rows = Any[]
	for line in eachsplit(s,'\n')
		isempty(strip(line)) && continue
		row,t = json_value(line)
		isempty(strip(t)) || err("JSONL record has trailing content $(fmts(strip(t)))")
		push!(rows,row)
	end
	rows
end

const ENTITIES = Dict("amp"=>"&","lt"=>"<","gt"=>">","quot"=>"\"","apos"=>"'")
function entity(s)
	endswith(s,';') || err("XML entity is unterminated")
	k = chop(s,head=1,tail=1)
	haskey(ENTITIES,k) && return ENTITIES[k]
	startswith(k,'#') || err("XML entity $(fmts(k)) is unsupported")
	hex = startswith(k,"#x")
	v = tryparse(UInt32,SubString(k,hex ? 3 : 2);base=hex ? 16 : 10)
	v===nothing && err("invalid XML entity: invalid digit found in string")
	isvalid(Char,v) || err("XML entity is out of range")
	string(Char(v))
end
function tag(s)
	t = cut(s,"<","XML expects an element")
	i = findfirst('>',t)
	i===nothing && err("XML tag is unterminated")
	v = split(SubString(t,1,prevind(t,i)))
	key = rstrip(get(v,1,""),'/')
	isempty(key) && err("XML tag has no name")
	String(key), SubString(t,i+1)
end
function xml_records(s)
	t = lstrip(s)
	if startswith(t,"<?")
		i = findfirst("?>",t)
		i===nothing && err("XML declaration is unterminated")
		t = lstrip(SubString(t,last(i)+1))
	end
	root,t = tag(t)
	endroot = "</$root>"
	rows = Fields[]
	while true
		t = lstrip(t)
		if startswith(t,endroot)
			isempty(strip(chopprefix(t,endroot))) || err("XML document has trailing content")
			return rows
		end
		name,t = tag(t)
		row = Fields()
		while true
			t = lstrip(t)
			if startswith(t,"</$name>")
				t = chopprefix(t,"</$name>")
				break
			end
			key,t = tag(t)
			i = findfirst("</$key>",t)
			i===nothing && err("XML field $(fmts(key)) is unterminated")
			v = SubString(t,1,prevind(t,first(i)))
			occursin('<',v) && err("XML field $(fmts(key)) nests elements")
			push!(row,key=>replace(v,r"&[^;]*(;|\z)"=>entity))
			t = SubString(t,last(i)+1)
		end
		push!(rows,row)
	end
end

function varint(b,p)
	v = 0
	for i in 1:9
		p < length(b) || err("SQLite varint is truncated")
		p += 1
		c = Int(b[p])
		i==9 && return (v<<8)|c,p
		v = (v<<7)|(c&127)
		c < 128 && return v,p
	end
end
function sqlite_record(x)
	body, p = varint(x,0)
	limit = body
	require(p<=limit<=length(x),"SQLite record is truncated")
	row = String[]
	while p<limit
		t,p = varint(x,p)
		if t==0
			push!(row,"")
		elseif 1<=t<=7
			w = (1,2,3,4,6,8,8)[t]
			v = unsigned_at(x,body,w,"SQLite value is truncated";be=true)
			push!(row,t==7 ? fmtd(reinterpret(Float64,v)) : string(signedword(v,w)))
			body += w
		elseif t==8 || t==9
			push!(row,string(t-8))
		elseif t>=13 && isodd(t)
			n = (t-13)÷2
			push!(row,utftext(span(x,body,n,"SQLite text is truncated"),"SQLite text"))
			body += n
		else
			err("SQLite serial type $t is unsupported")
		end
	end
	row
end
function sqlite_rows(b,size,root)
	rows = Vector{String}[]
	pages, seen = [root],Set{Int}()
	while !isempty(pages)
		page = pop!(pages)
		msg = "SQLite page $page is truncated"
		page>0 || err(msg)
		page in seen && err("SQLite page $page repeats")
		push!(seen,page)
		x = span(b,checked_mul(page-1,size,"SQLite page offset"),size,msg)
		num(p,n) = Int(unsigned_at(x,p,n,msg;be=true))
		h = page==1 ? 100 : 0
		kind, cells = num(h,1),num(h+3,2)
		if kind==5
			# Reverse push order visits the rightmost child last.
			push!(pages,num(h+8,4))
			for j in cells-1:-1:0
				p = num(h+12+2j,2)
				push!(pages,Int(unsigned_at(x,p,4,"SQLite interior cell is truncated";be=true)))
			end
		elseif kind==13
			for j in 0:cells-1
				n,p = varint(x,num(h+8+2j,2))
				_,p = varint(x,p)
				0<=n<=size-35 || err("SQLite page $page overflows; overflow pages are unsupported")
				push!(rows,sqlite_record(span(x,p,n,"SQLite record is truncated")))
			end
		else
			err("SQLite page type $kind is unsupported")
		end
	end
	rows
end
function sqlite_tables(b)
	length(b)>=18 && b[1:16]==codeunits("SQLite format 3\0") || err("SQLite header is absent")
	page = Int(b[17])<<8 | Int(b[18])
	page==1 && (page=65536)
	tables = Table[]
	for row in sqlite_rows(b,page,1)
		length(row)==5 || err("SQLite schema row has the wrong width")
		kind,name,_,root,sql = row
		(kind!="table" || startswith(name,"sqlite_")) && continue
		ix = tryparse(Int,root)
		ix===nothing && err("invalid SQLite root page: invalid digit found in string")
		parts = split(sql,'(';limit=2)
		length(parts)==2 || err("SQLite table $(fmts(name)) has no column list")
		s = first(rsplit(parts[2],')';limit=2))
		h = [String(strip(get(split(f),1,""),['"','\'',Char(96),'[',']'])) for f in split(s,',')]
		any(isempty,h) && err("SQLite table $(fmts(name)) has an unreadable column list")
		data = sqlite_rows(b,page,ix)
		for r in data
			length(r)<=length(h) || err("SQLite table $(fmts(name)) row exceeds $(length(h)) columns")
			append!(r,Iterators.repeated("",length(h)-length(r)))
		end
		push!(tables,Table(name,h,data))
	end
	isempty(tables) && err("SQLite database has no tables")
	tables
end

# HDF5 version 0 superblocks, 64-bit offsets, version 1 object headers.
const HTRUNC = "HDF5 file is truncated"
function hnum(b,p,n=8)
	v = unsigned_at(b,p,n,HTRUNC)
	v<=typemax(Int) || err(HTRUNC)
	Int(v)
end
function magic(b,p,s,msg)
	span(b,p,ncodeunits(s),msg)==codeunits(s) || err(msg)
end
function hmessages(b,h)
	hnum(b,h,1)==1 || err("HDF5 object header version is unsupported")
	left = hnum(b,h+2,2)
	work = [(h+16,hnum(b,h+8,4))]
	out = NTuple{3,Int}[]
	while left>0 && !isempty(work)
		p,n = pop!(work)
		span(b,p,n,HTRUNC)
		n<8 && continue
		k, len = hnum(b,p,2), hnum(b,p+2,2)
		body = p+8
		left -= 1
		len<=n-8 || err("HDF5 message is truncated")
		push!(work,(body+len,n-8-len))
		if k==0x10
			len>=16 || err("HDF5 continuation is truncated")
			push!(work,(hnum(b,body),hnum(b,body+8)))
		else
			push!(out,(k,body,len))
		end
	end
	out
end
function htree(f,b,root,keylen,chunk)
	nodes,seen = [root],Set{Int}()
	msg = chunk ? "HDF5 chunk b-tree is invalid" : "HDF5 group b-tree is invalid"
	while !isempty(nodes)
		node = pop!(nodes)
		node in seen && err(msg)
		push!(seen,node)
		magic(b,node,"TREE",msg)
		chunk && hnum(b,node+4,1)!=1 && err(msg)
		level,n = hnum(b,node+5,1), hnum(b,node+6,2)
		p = node+24
		for _ in 1:n
			child = hnum(b,p+keylen)
			if level>0
				push!(nodes,child)
			else
				f(p,child)
			end
			p += keylen+8
		end
	end
end
function datasets(b)
	length(b)>=8 && b[1:8]==UInt8[137,72,68,70,13,10,26,10] || err("HDF5 signature is absent")
	get(b,9,1)==0 || err("HDF5 superblock version is unsupported")
	get(b,14,0)==8 && get(b,15,0)==8 || err("HDF5 offset or length size is unsupported")
	root = hmessages(b,hnum(b,64))
	i = findlast(x->x[1]==0x11,root)
	i===nothing && err("HDF5 root group has no symbol table")
	p = root[i][2]
	tree, heap = hnum(b,p),hnum(b,p+8)
	magic(b,heap,"HEAP","HDF5 local heap is invalid")
	data = hnum(b,heap+24)
	out = Tuple{String,Int}[]
	htree(b,tree,8,false) do _,child
		magic(b,child,"SNOD","HDF5 symbol table node is invalid")
		for j in 0:hnum(b,child+6,2)-1
			entry = child+8+40j
			p = checked_add(data,hnum(b,entry),"HDF5 dataset name")
			p<length(b) || err(HTRUNC)
			z = findnext(iszero,b,p+1)
			z===nothing && err(HTRUNC)
			name = utftext(span(b,p,z-p-1,HTRUNC),"HDF5 dataset name")
			push!(out,(name,hnum(b,entry+8)))
		end
	end
	out
end
hcount(dims) = foldl((a,d)->checked_mul(a,d,"HDF5 dataset size"),dims;init=1)
function hchunks(b,addr,dims,shape,e,compressed,key)
	length(dims)==length(shape) || err("$key chunk rank differs from its shape")
	raw = zeros(UInt8,checked_mul(hcount(dims),e,"HDF5 dataset bytes"))
	n = hcount(shape)
	bytes = checked_mul(n,e,"HDF5 dataset bytes")
	htree(b,addr,16+8*length(dims),true) do p,child
		size = hnum(b,p,4)
		hnum(b,p+4,4)==0 || err("$key chunk filter mask is unsupported")
		origin = [hnum(b,p+8i) for i in eachindex(dims)]
		x = span(b,child,size,HTRUNC)
		chunk = compressed ? zlib_inflate(x) : x
		length(chunk)==bytes || err("$key chunk has the wrong size")
		for j in 0:n-1
			r,stride,index = j,1,0
			for k in reverse(eachindex(dims))
				r,coord = divrem(r,shape[k])
				if coord >= dims[k]-origin[k]
					index = -1
					break
				end
				index += (origin[k]+coord)*stride
				stride *= dims[k]
			end
			index<0 || copyto!(raw,index*e+1,chunk,j*e+1,e)
		end
	end
	raw
end
function hdf5_columns(b)
	out = Col[]
	for (name,head) in datasets(b)
		key = "HDF5 dataset $(fmts(name))"
		dims,chunks = Int[],Int[]
		addr, size, compressed, e, kind = nothing,0,false,0,'u'
		for (k,p,len) in hmessages(b,head)
			if k==1
				dims = [hnum(b,p+8i) for i in 1:hnum(b,p+1,1)]
			elseif k==3
				t = hnum(b,p,1)
				t>>4 <= 1 || err("HDF5 datatype version is unsupported")
				cl = t&15
				cl<=1 || err("HDF5 datatype class $cl of dataset $(fmts(name)) is unsupported")
				flags = hnum(b,p+1,1)
				iseven(flags) || err("$key is not little-endian")
				kind = cl==1 ? 'f' : (flags&8) != 0 ? 'i' : 'u'
				e = hnum(b,p+4,4)
			elseif k==8
				hnum(b,p,1)==3 || err("HDF5 data layout version is unsupported")
				cl = hnum(b,p+1,1)
				if cl==1
					addr,size = hnum(b,p+2),hnum(b,p+10)
				elseif cl==2
					rank = hnum(b,p+2,1)
					rank>0 || err(HTRUNC)
					addr = hnum(b,p+3)
					chunks = [hnum(b,p+11+4i,4) for i in 0:rank-2]
				else
					err("HDF5 data layout class $cl is unsupported")
				end
			elseif k==11
				compressed = occursin("deflate",String(collect(span(b,p,len,HTRUNC))))
				compressed || err("$key uses an unsupported filter")
			end
		end
		!isempty(dims) && e>0 || err("$key has no shape or type")
		e in (kind=='f' ? (4,8) : (1,2,4,8)) || err("$key element size $e is unsupported")
		addr===nothing && err("$key has no data address")
		n = hcount(dims)
		if isempty(chunks)
			size==checked_mul(n,e,"HDF5 dataset bytes") || err("$key has the wrong contiguous size")
			raw = span(b,addr,size,HTRUNC)
		else
			raw = hchunks(b,addr,dims,chunks,e,compressed,key)
		end
		x = [scalar(unsigned_at(raw,i*e,e,HTRUNC),e,kind) for i in 0:n-1]
		append!(out,columns(name,x,dims[1],n÷max(1,dims[1])))
	end
	isempty(out) && err("HDF5 file has no datasets")
	out
end

function Recipe.decode_tables(path,b)
	ex, name = D.ex(path), name_of(path)
	label = "dataset $path"
	if ex in ("json","jsonl","xml")
		s = utftext(b,label)
		return D.rw(label) do
			rows = ex=="xml" ? xml_records(s) : json_records(s,ex=="jsonl")
			[records_table(name,rows)]
		end
	elseif ex=="npz"
		c = Col[]
		for (entry,x) in D.rw(()->zip_entries(b),label)
			append!(c,D.rw(()->npy_columns(chopsuffix(entry,".npy"),x),"$label entry $entry"))
		end
		return [D.rw(()->array_table(name,c),label)]
	elseif ex in ("sqlite","sqlite3","db")
		return D.rw(()->sqlite_tables(b),label)
	elseif ex in ("h5","hdf5")
		return [D.rw(()->array_table(name,hdf5_columns(b)),label)]
	end
	[first(parse_table(path,b))]
end
end

end # module
