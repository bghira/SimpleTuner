/**
 * Admin Panel - Approval Rules Module
 *
 * Handles approval rule CRUD.
 */

window.adminApprovalMethods = {
    async loadApprovalRules() {
        this.approvalRulesLoading = true;
        try {
            const response = await fetch('/api/approvals/rules');
            if (response.ok) {
                const data = await response.json();
                this.approvalRules = data.rules || [];
            }
        } catch (error) {
            console.error('Failed to load approval rules:', error);
        } finally {
            this.approvalRulesLoading = false;
        }
    },

    async loadApprovalConditions() {
        this.approvalConditionsLoading = true;
        try {
            const response = await fetch('/api/approvals/conditions');
            if (response.ok) {
                const data = await response.json();
                this.approvalConditions = data.conditions || [];
            }
        } catch (error) {
            console.error('Failed to load approval conditions:', error);
        } finally {
            this.approvalConditionsLoading = false;
        }
    },

    async loadPendingApprovals() {
        if (this.pendingApprovalsLoading) return;
        this.pendingApprovalsLoading = true;
        this.pendingApprovalsError = '';
        try {
            const response = await fetch('/api/approvals/requests?pending_only=true');
            const data = await response.json();
            if (!response.ok) throw new Error(data.detail || 'Unable to load pending requests');
            this.pendingApprovals = data.requests;
            this.pendingApprovalCount = data.pending_count;
            this.pendingApprovalCost = this.approvalTotal(data.requests);
            this.selectedApprovalIds = this.selectedApprovalIds.filter(id => data.requests.some(req => req.id === id));
        } catch (error) {
            this.pendingApprovals = [];
            this.pendingApprovalCount = 0;
            this.pendingApprovalCost = 0;
            this.selectedApprovalIds = [];
            this.pendingApprovalsError = error.message;
        } finally {
            this.pendingApprovalsLoading = false;
        }
    },

    approvalRequester(request) {
        const user = this.users.find(u => u.id === request.user_id);
        return user?.username || 'User #' + request.user_id;
    },

    approvalProvider(request) {
        return { vast: 'Vast.ai', replicate: 'Replicate' }[request.provider] || request.provider;
    },

    approvalTotal(requests) {
        return requests.reduce((sum, req) => sum + req.estimated_cost, 0);
    },

    reviewApprovals(action, request) {
        const requests = request ? [request] : this.pendingApprovals.filter(req => this.selectedApprovalIds.includes(req.id));
        if (!requests.length || this.pendingApprovalsLoading) return;
        this.approvalReview = { action, requests, bulk: !request, notes: '', error: '', saving: false };
        this.$nextTick(() => this.$refs.requestReview.showModal());
    },

    async submitApprovalReview() {
        const review = this.approvalReview;
        const notes = review.notes.trim();
        const reject = review.action === 'reject';
        if (review.saving || (reject && !notes)) return;
        const ids = review.requests.map(req => req.id);
        const target = review.bulk ? 'bulk-' + review.action : ids[0] + '/' + review.action;
        const body = reject ? { reason: notes } : { notes };
        if (review.bulk) body.request_ids = ids;
        review.error = '';
        review.saving = true;
        try {
            const response = await fetch('/api/approvals/requests/' + target, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(body),
            });
            const data = await response.json();
            if (!response.ok) throw new Error(data.detail || 'Unable to review requests');
            this.$refs.requestReview.close();
            const result = reject ? 'Rejected' : 'Approved';
            const message = review.bulk ? `${result} ${data.succeeded} of ${data.total} requests` : result + ' request';
            window.showToast(message, data.failed ? 'warning' : 'success');
            await this.loadPendingApprovals();
        } catch (error) {
            review.error = error.message;
        } finally {
            review.saving = false;
        }
    },

    showCreateApprovalRuleForm() {
        this.editingApprovalRule = null;
        this.approvalRuleForm = {
            name: '',
            condition: 'cost_exceeds',
            threshold: '',
            required_approver_level: 'lead',
            priority: 0,
            is_active: true,
        };
        this.approvalRuleFormOpen = true;
    },

    showEditApprovalRuleForm(rule) {
        this.editingApprovalRule = rule;
        const {name, description, condition, threshold, required_approver_level, priority,
            is_active, applies_to_level, applies_to_provider, exempt_levels} = rule;
        this.approvalRuleForm = {name, description, condition, threshold, required_approver_level,
            priority, is_active, applies_to_level, applies_to_provider, exempt_levels};
        this.approvalRuleFormOpen = true;
    },

    approvalTriggers: {
        cost_exceeds: {name: 'Estimated cost exceeds', threshold: 'Amount (USD)'},
        daily_jobs_exceed: {name: 'Daily jobs exceed', threshold: 'Job count'},
        hardware_type: {name: 'Hardware matches', threshold: 'Hardware pattern'},
        provider: {name: 'Provider is', threshold: 'Provider ID'},
        user_level: {name: 'User level is below', threshold: 'User level'},
        config_pattern: {name: 'Config name matches', threshold: 'Config name pattern'},
        first_job: {name: 'First job'},
    },

    approvalRuleError: '',

    async saveApprovalRule() {
        this.approvalRuleError = '';
        this.saving = true;
        try {
            const payload = {...this.approvalRuleForm};
            payload.threshold = payload.condition === 'first_job' ? '' : String(payload.threshold);
            const url = '/api/approvals/rules' + (this.editingApprovalRule ? '/' + this.editingApprovalRule.id : '');
            const response = await fetch(url, {
                method: this.editingApprovalRule ? 'PATCH' : 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload),
            });

            if (response.ok) {
                if (window.showToast) {
                    window.showToast(this.editingApprovalRule ? 'Rule updated' : 'Rule created', 'success');
                }
                this.approvalRuleFormOpen = false;
                await this.loadApprovalRules();
            } else {
                const data = await response.json();
                this.approvalRuleError = Array.isArray(data.detail) ? data.detail[0].msg : data.detail;
            }
        } catch (error) {
            console.error('Failed to save approval rule:', error);
            this.approvalRuleError = 'Could not save the approval rule. Try again.';
        } finally {
            this.saving = false;
        }
    },

    async deleteApprovalRule(rule) {
        if (!confirm(`Delete approval rule "${rule.name}"?`)) return;

        try {
            const response = await fetch(`/api/approvals/rules/${rule.id}`, {
                method: 'DELETE',
            });
            if (response.ok) {
                if (window.showToast) window.showToast('Rule deleted', 'success');
                await this.loadApprovalRules();
            } else {
                if (window.showToast) window.showToast('Failed to delete rule', 'error');
            }
        } catch (error) {
            console.error('Failed to delete approval rule:', error);
            if (window.showToast) window.showToast('Failed to delete rule', 'error');
        }
    },

    getTriggerTypeName(triggerType) {
        return this.approvalTriggers[triggerType]?.name
            || this.approvalConditions.find(c => c.value === triggerType)?.description
            || triggerType;
    },
};
