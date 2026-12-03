# mk/fleet.mk — multi-node AIC: serving nodes behind an llm-d router.
#
# multi-node/ holds the deployment, which is inventory-driven and does not know
# whether its nodes are VMs:
#   ansible/nodes.yml   AIC serving stack on every host in group aic_nodes
#   ansible/router.yml  llm-d router + Envoy + Prometheus + Grafana on aic_router
#   smoke.py            functional check through the router
#
# The fleet-* targets supply the nodes as nine QEMU guests on this host
# (multi-node/qemu-fleet.xml, run by qemu-tool), with this host as the router.
# The multi-node-* targets run the same playbooks against an inventory you
# write for real hosts.  Walkthrough: docs/MULTI_NODE.md.

FLEET_XML      ?= $(REPO_ROOT)/multi-node/qemu-fleet.xml
FLEET_PROJECT  ?= aic-multinode
FLEET_STATE    ?= $(or $(XDG_STATE_HOME),$(HOME)/.local/state)/qemu-tool/stacks
FLEET_STACK    ?= $(FLEET_STATE)/$(FLEET_PROJECT)
FLEET_IMAGES   ?= $(or $(XDG_DATA_HOME),$(HOME)/.local/share)/qemu-tool/images
FLEET_KEY      ?= $(or $(XDG_DATA_HOME),$(HOME)/.local/share)/qemu-tool/quickstart-key/id_rsa
# Boot only: the guests' serving stack never touches the rocjitsu GPU, and
# quick-start's own `test` verb moves RDMA traffic between guests.  The
# guests are sized in the XML, so quick-start must not resize them, and the
# router node runs the only Prometheus/Grafana.  --key-dir is explicit because
# qemu-tool would otherwise pick /var/lib/qemu-tool/quickstart-key where that
# is writable, and boot the guests with a key FLEET_KEY is not; it names the
# key id_rsa, so FLEET_KEY must keep that file name.
FLEET_QS        = qemu-tool quick-start --xml $(FLEET_XML) --stack-dir $(FLEET_STACK) \
                  --images $(FLEET_IMAGES) --key-dir $(dir $(FLEET_KEY)) \
                  --no-size-from-host --no-metrics
FLEET_INV       = -i $(FLEET_STACK)/fleet-inventory.yml -i $(FLEET_STACK)/aic-inventory.yml
FLEET_ANSIBLE   = ansible-playbook -f 9 $(FLEET_INV) --private-key $(FLEET_KEY) \
                  -e @$(REPO_ROOT)/multi-node/fleet-vars.yml
AIC_ROUTER_DIR ?= $(or $(XDG_STATE_HOME),$(HOME)/.local/state)/aic-router
AIC_ROUTER_URL ?= http://127.0.0.1:8081

# Your inventory for real hosts; see multi-node/ansible/inventory.example.yml.
MN_INVENTORY   ?=

.PHONY: fleet-preflight fleet-up fleet-deploy fleet-router fleet-smoke fleet-all \
        fleet-ssh fleet-down fleet-inventory \
        multi-node-deploy multi-node-smoke multi-node-router-down

fleet-preflight:
	@$(FLEET_QS) preflight

fleet-up:
	@$(FLEET_QS) --yes up

fleet-inventory:
	@$(REPO_ROOT)/multi-node/fleet-inventory.sh $(FLEET_PROJECT) $(FLEET_STACK)/aic-inventory.yml

fleet-deploy: fleet-inventory
	@$(FLEET_ANSIBLE) $(REPO_ROOT)/multi-node/ansible/nodes.yml

fleet-router: fleet-inventory
	@$(FLEET_ANSIBLE) -e aic_router_dir=$(AIC_ROUTER_DIR) $(REPO_ROOT)/multi-node/ansible/router.yml

fleet-smoke multi-node-smoke:
	@python3 $(REPO_ROOT)/multi-node/smoke.py --router $(AIC_ROUTER_URL) \
	    --endpoints $(AIC_ROUTER_DIR)/epp/endpoints.yaml

# Each step needs the one before it, so they must not run in parallel under -j.
fleet-all:
	@$(MAKE) --no-print-directory -j1 fleet-up fleet-deploy fleet-router fleet-smoke

fleet-ssh:
	@test -n "$(G)" || { echo "usage: make fleet-ssh G=aic-3" >&2; exit 2; }
	@n=$$(printf '%s' "$(G)" | sed -n 's/^aic-\([0-9][0-9]*\)$$/\1/p'); \
	test -n "$$n" || { echo "fleet-ssh: G must be aic-N" >&2; exit 2; }; \
	port=$$(awk -v h="$(G):" '$$1 == h { f = 1 } f && /ansible_port:/ { print $$2; exit }' \
	    $(FLEET_STACK)/fleet-inventory.yml); \
	exec ssh -i $(FLEET_KEY) -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
	    -o LogLevel=ERROR -p "$$port" ubuntu@127.0.0.1

# The guests' disks are kept; `fleet-up` boots them as they were left.
fleet-down: multi-node-router-down
	@$(FLEET_QS) --yes down

multi-node-router-down:
	@if [ -f $(AIC_ROUTER_DIR)/compose.yml ]; then \
	    docker compose -f $(AIC_ROUTER_DIR)/compose.yml down; fi

# multi-node-smoke and multi-node-router-down read AIC_ROUTER_DIR on this
# host, so the router renders there too; they need the router on this host.
multi-node-deploy:
	@test -n "$(MN_INVENTORY)" || { echo "set MN_INVENTORY=<your inventory>" >&2; exit 2; }
	@ansible-playbook -i $(MN_INVENTORY) -e aic_router_dir=$(AIC_ROUTER_DIR) \
	    $(REPO_ROOT)/multi-node/ansible/site.yml
