#!/bin/bash
# Inside the guest: make an installed kernel the one GRUB boots, and reboot.
#
#   sudo ./guest-boot-kernel.sh 7.2.6-kvsglvec+
#
# The published image pins its own kernel with GRUB_TOP_LEVEL in
# /etc/default/grub.d; a file sorting after it overrides the pin.
set -euo pipefail

kver=${1:?usage: guest-boot-kernel.sh KERNEL_RELEASE}
[ -e "/boot/vmlinuz-$kver" ] || { echo "no /boot/vmlinuz-$kver" >&2; exit 1; }

cat > /etc/default/grub.d/zz-kvsgl.cfg <<EOF
GRUB_TOP_LEVEL="/boot/vmlinuz-$kver"
GRUB_DEFAULT=0
EOF
update-grub > /dev/null 2>&1
systemd-run --on-active=1 systemctl reboot > /dev/null 2>&1
echo "rebooting into $kver"
