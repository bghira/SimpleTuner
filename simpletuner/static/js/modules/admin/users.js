/**
 * Admin Panel - Users Management Module
 *
 * Handles user CRUD, filtering, and credential checks.
 */

window.adminUserMethods = {
    async loadUsers() {
        this.usersLoading = true;
        try {
            const response = await fetch('/api/users/');
            if (response.ok) {
                const data = await response.json();
                // API returns array directly or {users: [...]}
                this.users = Array.isArray(data) ? data : (data.users || []);
                this.filterUsers();
            }
        } catch (error) {
            console.error('Failed to load users:', error);
            if (window.showToast) window.showToast('Failed to load users', 'error');
        } finally {
            this.usersLoading = false;
        }
    },

    filterUsers() {
        const query = (this.userSearch || '').toLowerCase().trim();
        if (!query) {
            this.filteredUsers = this.users;
            return;
        }
        this.filteredUsers = this.users.filter(user => {
            return (user.username || '').toLowerCase().includes(query) ||
                   (user.email || '').toLowerCase().includes(query) ||
                   (user.display_name || '').toLowerCase().includes(query);
        });
    },

    showCreateUserForm() {
        this.error = null;
        this.editingUser = null;
        this.userForm = {
            email: '',
            username: '',
            display_name: '',
            password: '',
            is_admin: false,
            is_active: true,
            level_names: [],
        };
        this.userFormOpen = true;
    },

    showEditUserForm(user) {
        this.error = null;
        this.editingUser = user;
        this.userForm = {
            email: user.email,
            username: user.username,
            display_name: user.display_name || '',
            password: '',
            is_admin: user.is_admin,
            is_active: user.is_active,
            level_names: user.levels.map(level => level.name),
        };
        this.userFormOpen = true;
    },

    async updateUserLevels(user, names) {
        const url = `/api/users/${user.id}/levels`;
        const assigned = user.levels.map(level => level.name);
        for (const name of names.filter(name => !assigned.includes(name))) {
            const response = await fetch(url, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ level_name: name }),
            });
            if (!response.ok) return response;
        }
        for (const name of assigned.filter(name => !names.includes(name))) {
            const response = await fetch(`${url}/${encodeURIComponent(name)}`, { method: 'DELETE' });
            if (!response.ok) return response;
        }
    },

    async saveUser() {
        this.saving = true;
        this.error = null;
        try {
            let response;
            if (this.editingUser) {
                const payload = {
                    display_name: this.userForm.display_name || null,
                    is_admin: this.userForm.is_admin,
                    is_active: this.userForm.is_active,
                };
                if (this.userForm.password) {
                    payload.password = this.userForm.password;
                }
                response = await fetch(`/api/users/${this.editingUser.id}`, {
                    method: 'PATCH',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(payload),
                });
                if (response.ok) {
                    const failure = await this.updateUserLevels(this.editingUser, this.userForm.level_names);
                    if (failure) {
                        this.userFormOpen = false;
                        await this.loadUsers();
                        const data = await failure.json();
                        window.showToast?.(data.detail || 'Some access levels could not be updated. Review the user’s levels.', 'error');
                        return;
                    }
                }
            } else {
                response = await fetch('/api/users', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        email: this.userForm.email,
                        username: this.userForm.username,
                        password: this.userForm.password,
                        display_name: this.userForm.display_name || null,
                        is_admin: this.userForm.is_admin,
                        level_names: this.userForm.level_names,
                    }),
                });
            }

            if (response.ok) {
                if (window.showToast) {
                    window.showToast(this.editingUser ? 'User updated' : 'User created', 'success');
                }
                this.userFormOpen = false;
                await this.loadUsers();
            } else {
                const data = await response.json();
                this.error = window.UIHelpers?.extractErrorMessage(data, 'Failed to save user') || 'Failed to save user';
            }
        } catch (error) {
            console.error('Failed to save user:', error);
            this.error = 'Could not save the user. Check your connection and try again.';
        } finally {
            this.saving = false;
        }
    },

    confirmDeleteUser(user) {
        if (user.id === this.currentUser?.id) {
            if (window.showToast) window.showToast('Cannot delete yourself', 'error');
            return;
        }
        this.deletingUser = user;
        this.deleteUserOpen = true;
    },

    async deleteUser() {
        if (!this.deletingUser) return;
        this.saving = true;
        try {
            const response = await fetch(`/api/users/${this.deletingUser.id}`, {
                method: 'DELETE',
            });
            if (response.ok) {
                if (window.showToast) window.showToast('User deleted', 'success');
                this.deleteUserOpen = false;
                this.deletingUser = null;
                await this.loadUsers();
            } else {
                const data = await response.json();
                if (window.showToast) window.showToast(data.detail || 'Failed to delete user', 'error');
            }
        } catch (error) {
            console.error('Failed to delete user:', error);
            if (window.showToast) window.showToast('Failed to delete user', 'error');
        } finally {
            this.saving = false;
        }
    },

    // ==================== Permission Overrides ====================

    openPermissionOverridesModal(user) {
        this.permissionOverridesUser = user;
        this.newOverride = { permission: '', action: '' };
        this.permissionOverridesModalOpen = true;
    },

    closePermissionOverridesModal() {
        this.permissionOverridesModalOpen = false;
        this.permissionOverridesUser = null;
    },

    async savePermissionOverride() {
        const { permission, action } = this.newOverride;
        const url = `/api/users/${this.permissionOverridesUser.id}/permissions`;
        this.saving = true;
        try {
            const response = action === 'remove'
                ? await fetch(`${url}/${encodeURIComponent(permission)}`, { method: 'DELETE' })
                : await fetch(url, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ permission_name: permission, granted: action === 'grant' }),
                });
            if (!response.ok) {
                const data = await response.json();
                window.showToast?.(data.detail || 'Failed to update permission', 'error');
                return;
            }
            window.showToast?.(`Updated ${permission}`, 'success');
            this.closePermissionOverridesModal();
        } catch (error) {
            console.error('Failed to update permission:', error);
            window.showToast?.('Failed to update permission', 'error');
        } finally {
            this.saving = false;
        }
    },
};
