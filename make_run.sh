#!/bin/sh
# Copy the case into runs/<name> with a chosen wall model and angle of attack.
#   ./make_run.sh NAME WALLMODEL ALPHA_DEG [DIFFUSE_FRACTION]
# e.g. ./make_run.sh specular_a10 SpecularReflection 10
set -e
cd "${0%/*}"
name=$1; wall=$2; alpha=$3; fd=${4:-1}
dst=runs/$name
[ -e "$dst" ] && { echo "$dst exists"; exit 1; }
mkdir -p "$dst"
cp -R Allrun Allclean 0.orig constant system post "$dst"/
rm -rf "$dst/constant/polyMesh"
sed -i '' -e "s/^wallModel .*/wallModel        $wall;/" \
          -e "s/^diffuseFraction .*/diffuseFraction  $fd;/" \
          -e "s/^alphaDeg .*/alphaDeg    $alpha;          \/\/ angle of attack in the x-y plane [deg]/" \
          "$dst/system/caseParameters"
grep -E '^(wallModel|diffuseFraction|alphaDeg)' "$dst/system/caseParameters"
