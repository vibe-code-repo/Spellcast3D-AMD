# Spellcast3D-AMD: part of the AMD/ROCm port of Spellcast3D (https://github.com/IgorAherne/spellcast3d).
# Copyright (c) 2026 Spellcast3D-AMD contributors. Licensed under the AGPL-3.0 (see code/LICENSE and NOTICE).
# prepares the cumesh checkout for hipify: stale generated files out, CUB namespace -> hipCUB
D=$1
git -C $D clean -fdxq -e eigen
grep -rlE '\bcub::' $D/src --include=*.cu --include=*.cuh --include=*.h | xargs -r sed -i 's/\bcub::/hipcub::/g'
echo "prep done"
S=$D/src
sed -i 's/__device__ __forceinline__ Vec3f()/__host__ __device__ __forceinline__ Vec3f()/; s/__device__ __forceinline__ Vec3f::Vec3f() {/__host__ __device__ __forceinline__ Vec3f::Vec3f() {/' $S/dtypes.cuh
sed -i 's/::cuda::std::tuple<int&, int&, int&>/::rocprim::tuple<int\&, int\&, int\&>/; s/return {key.x, key.y, key.z};/return ::rocprim::tuple<int\&, int\&, int\&>(key.x, key.y, key.z);/' $S/clean_up.cu
sed -i 's/::cuda::std::plus()/hipcub::Sum()/' $S/atlas.cu
grep -n 'Vec3f()' $S/dtypes.cuh | head -3; grep -n 'rocprim::tuple' $S/clean_up.cu | head -3
sed -i '/--extended-lambda/d; /--expt-relaxed-constexpr/d' $D/setup.py $D/third_party/cubvh/setup.py
