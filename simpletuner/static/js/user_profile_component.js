/**
 * User Profile Component
 *
 * Alpine.js component for managing user profile and avatar.
 */

window.userProfileComponent = function() {
    let loadRequest;
    return {
        loading: true,
        saving: false,
        uploading: false,
        error: null,

        profile: null,
        form: { display_name: '' },

        init() {
            this.$el.addEventListener('show.bs.modal', () => this.loadProfile());
            this.$el.addEventListener('hidden.bs.modal', () => {
                loadRequest?.abort();
                document.getElementById('account-menu').focus();
            });
        },

        async loadProfile() {
            if (this.saving || this.uploading) return;
            this.loading = true;
            this.profile = null;
            this.error = null;
            const request = new AbortController();
            loadRequest = request;

            try {
                const response = await fetch('/api/users/me/profile', { signal: request.signal });
                const data = await response.json();
                if (request.signal.aborted) return;
                if (response.ok) {
                    this.profile = data;
                    this.form.display_name = data.display_name || '';
                } else {
                    this.error = data.detail || 'Failed to load profile';
                }
            } catch (error) {
                if (request.signal.aborted) return;
                console.error('Failed to load profile:', error);
                this.error = 'Failed to load profile';
            } finally {
                if (!request.signal.aborted) this.loading = false;
            }
        },

        hasChanges() {
            return this.profile && this.form.display_name !== (this.profile.display_name || '');
        },

        async saveProfile() {
            if (this.saving || this.uploading || !this.hasChanges()) return;

            document.getElementById('profile-display-name').focus();
            this.saving = true;
            this.error = null;

            try {
                const response = await fetch('/api/users/me/profile', {
                    method: 'PATCH',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ display_name: this.form.display_name }),
                });

                if (response.ok) {
                    this.profile = await response.json();
                    this.form.display_name = this.profile.display_name || '';
                    if (window.showToast) window.showToast('Profile updated', 'success');
                    this.updateTopbarUserInfo();
                } else {
                    const data = await response.json();
                    this.error = data.detail || 'Failed to save profile';
                }
            } catch (error) {
                console.error('Failed to save profile:', error);
                this.error = 'Failed to save profile';
            } finally {
                this.saving = false;
            }
        },

        async uploadAvatar(event) {
            const file = event.target.files?.[0];
            if (!file) return;
            event.target.value = '';

            // Validate file type
            const validTypes = ['image/png', 'image/jpeg', 'image/gif', 'image/webp'];
            if (!validTypes.includes(file.type)) {
                this.error = 'Please upload a PNG, JPEG, GIF, or WebP image';
                return;
            }

            // Validate file size (512KB max)
            if (file.size > 512 * 1024) {
                this.error = 'Image must be smaller than 512KB';
                return;
            }

            this.uploading = true;
            this.error = null;

            try {
                // Convert to data URL
                const dataUrl = await this.fileToDataUrl(file);

                const response = await fetch('/api/users/me/avatar/upload', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ data_url: dataUrl }),
                });

                if (response.ok) {
                    const data = await response.json();
                    this.profile.avatar_url = data.avatar_url + '?t=' + Date.now();
                    if (window.showToast) window.showToast('Avatar uploaded', 'success');
                    this.updateTopbarUserInfo();
                } else {
                    const data = await response.json();
                    this.error = data.detail || 'Failed to upload avatar';
                }
            } catch (error) {
                console.error('Failed to upload avatar:', error);
                this.error = 'Failed to upload avatar';
            } finally {
                this.uploading = false;
            }
        },

        async removeAvatar() {
            if (!confirm('Remove your avatar?')) return;

            this.saving = true;
            this.error = null;

            try {
                const response = await fetch('/api/users/me/avatar', {
                    method: 'DELETE',
                });

                if (response.ok) {
                    this.profile.avatar_url = null;
                    if (window.showToast) window.showToast('Avatar removed', 'success');
                    this.updateTopbarUserInfo();
                } else {
                    const data = await response.json();
                    this.error = data.detail || 'Failed to remove avatar';
                }
            } catch (error) {
                console.error('Failed to remove avatar:', error);
                this.error = 'Failed to remove avatar';
            } finally {
                this.saving = false;
            }
        },

        fileToDataUrl(file) {
            return new Promise((resolve, reject) => {
                const reader = new FileReader();
                reader.onload = () => resolve(reader.result);
                reader.onerror = reject;
                reader.readAsDataURL(file);
            });
        },

        formatDate(isoString) {
            return window.UIHelpers?.formatDate(isoString, { fallback: 'Unknown' }) || 'Unknown';
        },

        updateTopbarUserInfo() {
            const currentUser = this.$store.cloudAuth.currentUser;
            if (currentUser?.id !== this.profile.id) return;
            currentUser.display_name = this.profile.display_name;
            currentUser.avatar_url = this.profile.avatar_url;
        },
    };
};
