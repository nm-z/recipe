# build.jl: build.rs equivalent, two roles.
#  · Included by recipe.jl as module Recipe.BLD (sees SHARED: FL/FF/IF pack, MR, …):
#    templates(manifest::Dict, source::String) → Dict("amd:default" => IR, "amd:-f32" => …, "amd:gfx11-f16" => …,
#    "nvidia:default" => …) with the keys Rust put in RECIPE_AMD_IR / RECIPE_NV_IR. Parity: byte-identical to Rust's
#    OUT_DIR/recipe-{amd,nvidia}*.ll. No CPU target (compile_cpu and CPU_REPLACEMENTS are dropped).
#  · Run as `julia build.jl OUT`: packages the single executable OUT/recipe (PackageCompiler app + launcher.c payload).

# ---- templates (port of build.rs; no CPU target) ----
const _PFX = "declare i32 @llvm.amdgcn.workgroup.id.x()\ndeclare i32 @recipe.workgroup.size.x()\ndefine internal i32 @global_id() #1 { entry:\n%lane = call i32 @llvm.amdgcn.workitem.id.x() %group = call i32 @llvm.amdgcn.workgroup.id.x()\n%width = call i32 @recipe.workgroup.size.x() %base = mul i32 %group, %width %id = add i32 %base, %lane ret i32 %id }\n@RECIPE_GRID_BARRIER@"
const _AMDGB = "declare void @__ockl_grid_sync()\ndefine internal void @grid_barrier(i32 %threads) #1 { entry: call void @__ockl_grid_sync() ret void }"
const _NVGB = """declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
@RECIPE_GRID_BARRIER@ = internal addrspace(1) global [2 x i32] zeroinitializer, align 4
define internal i32 @global_id() #1 { entry:
%lane = call i32 @llvm.nvvm.read.ptx.sreg.tid.x() %block = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
%group = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x() %base = mul i32 %group, %block %id = add i32 %base, %lane ret i32 %id }
define internal void @grid_barrier(i32 %threads) #1 { entry:
%id = call i32 @global_id() %is_leader = icmp eq i32 %id, 0
br i1 %is_leader, label %reset, label %wait_reset
reset: %counter = getelementptr inbounds [2 x i32], ptr addrspace(1) @RECIPE_GRID_BARRIER@, i64 0, i64 1
store atomic i32 0, ptr addrspace(1) %counter monotonic, align 4 br label %wait_reset
wait_reset: call void @llvm.nvvm.barrier.cta.sync.aligned.all(i32 0)
%done_reset = phi i1 [ true, %reset ], [ false, %entry ] br i1 %is_leader, label %count, label %wait_count
count: %count_ptr = getelementptr inbounds [2 x i32], ptr addrspace(1) @RECIPE_GRID_BARRIER@, i64 0, i64 0
%old = atomicrmw add ptr addrspace(1) %count_ptr, i32 1 monotonic, align 4 %next = add i32 %old, 1
%last = icmp eq i32 %next, %threads br i1 %last, label %publish, label %wait_count
publish: fence release %flag = getelementptr inbounds [2 x i32], ptr addrspace(1) @RECIPE_GRID_BARRIER@, i64 0, i64 1
store atomic i32 1, ptr addrspace(1) %flag monotonic, align 4 br label %wait_count
wait_count: %done = phi i1 [ true, %publish ], [ false, %count ], [ false, %wait_reset ]
%ready_ptr = getelementptr inbounds [2 x i32], ptr addrspace(1) @RECIPE_GRID_BARRIER@, i64 0, i64 1 br label %spin
spin: %ready = load atomic i32, ptr addrspace(1) %ready_ptr monotonic, align 4 %open = icmp ne i32 %ready, 0
br i1 %open, label %acquired, label %pause
pause: call void asm sideeffect \"nanosleep.u32 64;\", \"\"() br label %spin
acquired: fence acquire call void @llvm.nvvm.barrier.cta.sync.aligned.all(i32 0) ret void }
declare void @llvm.nvvm.barrier.cta.sync.aligned.all(i32)"""
_REP = [
    ("attributes #0 = { nounwind convergent \"target-cpu\"=\"gfx900\" \"target-features\"=\"+16-bit-insts,+ci-insts,+dpp,+gfx8-insts,+gfx9-insts,+s-memrealtime,+s-memtime-inst,+wavefrontsize64\" }", "attributes #0 = { nounwind convergent \"target-cpu\"=\"gfx900\" }"),
    ("!0 = !{i32 1, !\"amdhsa_code_object_version\", i32 600}\n", ""),
    ("!llvm.module.flags = !{!0}\n", ""),
]
function _amdt(src)
    s = src
    for (a,b) in _REP; s = replace(s, a=>b); end
    p = first(something(findfirst("define void @recipe_main", s), 0:0))
    p == 0 && return s
    _PFX * "\n" * _AMDGB * "\n" * s[p:end]
end
function _nvt(src)
    s = replace(src, "target triple = \"amdgcn-amd-amdhsa\""=>"target triple = \"nvptx64-nvidia-cuda\"")
    s = replace(src, "target datalayout = \"e-p:64:64-p1:64:64-p2:32:32-p3:32:32-p4:64:64-p5:32:32-p6:32:32-p7:160:256:256:32-p8:128:128:128:48-p9:192:256:256:32-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-v2048:2048-n32:64-S32-A5-G1-ni:7:8:9\""
        => "target datalayout = \"e-p:64:64-p1:64:64-p5:128:128-p7:160:256:256:32-i64:64-i128:128-v16:16-v32:32-n16:32:64\"")
    for (a,b) in _REP; s = replace(s, a=>b); end
    s = replace(s, "attributes #0 = { nounwind convergent \"target-cpu\"=\"gfx900\" }"=>"attributes #0 = { nounwind convergent }")
    s = replace(s, "attributes #1 = { nounwind convergent }"=>"attributes #1 = { nounwind }")
    p = first(something(findfirst("define void @recipe_main", s), 0:0))
    p == 0 && return s
    _NVGB * "\n" * s[p:end]
end
function templates(m::AbstractDict, src::AbstractString)
    a=_amdt(src); n=_nvt(src)
    D = Dict{String,String}("amd:default"=>a,"nvidia:default"=>n)
    for k in ("-f16","-bf16","-f32","-f64","-tf32","-fp8","-int1","-int4","-int8")
        D["amd:$k"]=a; D["nvidia:$k"]=n
    end
    for g in ("gfx11","gfx12"); for k in ("-f16","-bf16","-f32","-fp8","-int4","-int8"); D["amd:$g$k"]=a; end; end
    D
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
