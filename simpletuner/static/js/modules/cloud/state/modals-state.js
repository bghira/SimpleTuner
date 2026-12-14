/**
 * Modals State Factory
 *
 * State for the admin modal.
 */

window.cloudModalsStateFactory = function() {
    return {
        adminModal: {
            open: false,
            tab: 'users',
            users: [],
            filteredUsers: [],
            usersLoading: false,
            userSearch: '',
            levels: [],
            levelsLoading: false,
            rules: [],
            filteredRules: [],
            rulesLoading: false,
            ruleTypeFilter: '',
            ruleFormOpen: false,
            editingRule: null,
            ruleForm: {
                name: '',
                resource_type: 'config',
                pattern: '',
                action: 'allow',
                priority: 0,
                description: '',
            },
            levelRulesOpen: false,
            editingLevel: null,
            selectedLevelRules: [],
            userFormOpen: false,
            editingUser: null,
            userForm: {
                email: '',
                username: '',
                display_name: '',
                password: '',
                is_admin: false,
                is_active: true,
                level_names: ['researcher'],
            },
            deleteUserOpen: false,
            deletingUser: null,
            saving: false,
        },
    };
};
