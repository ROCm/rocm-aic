# mk/fleet.mk — the AIC 10-node fleet on qemu-tool (qemu-minimal)
#
# The fleet is nine `client` guests (gfx1250 + NVMe + ernic mesh) and one
# `server` guest (NFS-over-RDMA / NVMe-oF), declared in
# qemu-fleet/aic-10node.xml and run by qemu-tool's own quick-start.  See
# docs/QEMU_FLEET.md for the walkthrough.
#
# Prerequisite: qemu-tool (>= the fleet-XML rev) on PATH, e.g.
#   uv tool install -e ~/Projects/qemu-minimal/qemu --force

FLEET_XML      ?= $(REPO_ROOT)/qemu-fleet/aic-10node.xml
FLEET_FLAVOR   ?= storage
FLEET_STACK    ?= $(HOME)/.local/share/qemu-tool/stacks/aic-10node
FLEET_INV      ?= $(FLEET_STACK)/fleet-inventory.yml
# quick-start sizes guests from the host unless told not to; the overlay's
# explicit 2 vCPU / 4 GiB is what we validated for snoc-strix, so pin it.
FLEET_SIZE_ARG ?= --no-size-from-host

.PHONY: fleet-check fleet-preflight fleet-up fleet-test fleet-deploy fleet-down fleet-ssh

fleet-check: ## Check this host can run the fleet (read-only)
	@qemu-tool check --xml $(FLEET_XML)

fleet-preflight: ## Preflight the exact quick-start invocation, touch nothing
	@qemu-tool quick-start --flavor $(FLEET_FLAVOR) --xml $(FLEET_XML) \
		--stack-dir $(FLEET_STACK) $(FLEET_SIZE_ARG) preflight

fleet-up: ## Pull images, generate and boot the 10-guest stack (no tests)
	@qemu-tool quick-start --flavor $(FLEET_FLAVOR) --xml $(FLEET_XML) \
		--stack-dir $(FLEET_STACK) $(FLEET_SIZE_ARG) --yes up

fleet-test: ## Configure and test a stack that is already up (GPU probe, mesh, NVMe, NFS-over-RDMA)
	@qemu-tool quick-start --flavor $(FLEET_FLAVOR) --xml $(FLEET_XML) \
		--stack-dir $(FLEET_STACK) $(FLEET_SIZE_ARG) --yes test

fleet-deploy: ## Deploy the AIC serving stack (LMCache + vLLM) into the client guests
	@ansible-playbook -i $(FLEET_INV) $(REPO_ROOT)/qemu-fleet/ansible/site.yml

fleet-down: ## Shut the fleet down (keeps overlays; --clean-overlays on quick-start resets)
	@qemu-tool down -f $(FLEET_STACK)/docker-compose.yml

fleet-ssh: ## fleet-ssh G=aic-client-1 — shell into a guest
	@qemu-tool ssh $(G)
