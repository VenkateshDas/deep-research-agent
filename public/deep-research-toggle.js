/**
 * Deep Research Mode Toggle
 * Adds a toggle button/icon in the Chainlit chat input area
 * Similar to ChatGPT's research mode toggle
 */

(function() {
    'use strict';

    // State management
    let deepResearchMode = false;
    const STORAGE_KEY = 'chainlit_deep_research_mode';

    // Load saved state from localStorage
    try {
        const saved = localStorage.getItem(STORAGE_KEY);
        if (saved !== null) {
            deepResearchMode = saved === 'true';
        }
    } catch (e) {
        console.warn('Could not load deep research mode state:', e);
    }

    /**
     * Find the chat input container
     */
    function findInputContainer() {
        // Chainlit uses various selectors - try multiple approaches
        const selectors = [
            'textarea[placeholder*="message"]',
            'textarea[placeholder*="Message"]',
            'textarea[data-testid*="input"]',
            'form textarea',
            '.chat-input textarea',
            '[role="textbox"]'
        ];

        for (const selector of selectors) {
            const element = document.querySelector(selector);
            if (element) {
                return element.closest('form') || element.parentElement;
            }
        }

        // Fallback: look for form containing textarea
        const textareas = document.querySelectorAll('textarea');
        for (const textarea of textareas) {
            const form = textarea.closest('form');
            if (form) return form;
            const parent = textarea.parentElement;
            if (parent && parent.querySelector('button[type="submit"]')) {
                return parent;
            }
        }

        return null;
    }

    /**
     * Create the toggle button element
     */
    function createToggleButton() {
        const button = document.createElement('button');
        button.type = 'button';
        button.className = 'deep-research-toggle';
        button.setAttribute('aria-label', 'Toggle Deep Research Mode');
        button.setAttribute('title', deepResearchMode ? 'Deep Research Mode: ON' : 'Deep Research Mode: OFF');
        
        // Create telescope icon SVG (matching Lucide Telescope icon style)
        const iconSvg = `
            <svg width="28" height="28" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
                <!-- Telescope tube -->
                <path d="M12 21v-3" stroke="currentColor" stroke-width="1.25" stroke-linecap="round" stroke-linejoin="round"/>
                <path d="M6 3h12" stroke="currentColor" stroke-width="1.25" stroke-linecap="round" stroke-linejoin="round"/>
                <path d="M6 3l2 2" stroke="currentColor" stroke-width="1.25" stroke-linecap="round" stroke-linejoin="round"/>
                <path d="M18 3l-2 2" stroke="currentColor" stroke-width="1.25" stroke-linecap="round" stroke-linejoin="round"/>
                <!-- Telescope body -->
                <path d="M8 5h8" stroke="currentColor" stroke-width="1.25" stroke-linecap="round" stroke-linejoin="round"/>
                <path d="M4 7h16" stroke="currentColor" stroke-width="1.25" stroke-linecap="round" stroke-linejoin="round"/>
                <!-- Lens/objective -->
                <circle cx="12" cy="7" r="2" stroke="currentColor" stroke-width="1.25" fill="${deepResearchMode ? 'currentColor' : 'none'}" opacity="${deepResearchMode ? '0.2' : '1'}"/>
                <!-- Tripod/base -->
                <path d="M12 18l-3-3" stroke="currentColor" stroke-width="1.25" stroke-linecap="round" stroke-linejoin="round"/>
                <path d="M12 18l3-3" stroke="currentColor" stroke-width="1.25" stroke-linecap="round" stroke-linejoin="round"/>
                <path d="M9 15h6" stroke="currentColor" stroke-width="1.25" stroke-linecap="round" stroke-linejoin="round"/>
                <!-- Star indicator when active -->
                ${deepResearchMode ? `
                    <circle cx="12" cy="7" r="0.8" fill="currentColor" opacity="0.9"/>
                    <path d="M10 5l2 2-2 2M14 5l-2 2 2 2" stroke="currentColor" stroke-width="0.6" opacity="0.7"/>
                ` : ''}
            </svg>
        `;
        
        button.innerHTML = iconSvg;
        
        // Add active state class
        if (deepResearchMode) {
            button.classList.add('active');
        }
        
        // Click handler
        button.addEventListener('click', function(e) {
            e.preventDefault();
            e.stopPropagation();
            toggleDeepResearch();
        });

        return button;
    }

    /**
     * Toggle deep research mode
     */
    function toggleDeepResearch() {
        deepResearchMode = !deepResearchMode;
        
        // Update button state
        const button = document.querySelector('.deep-research-toggle');
        if (button) {
            if (deepResearchMode) {
                button.classList.add('active');
                button.setAttribute('title', 'Deep Research Mode: ON');
            } else {
                button.classList.remove('active');
                button.setAttribute('title', 'Deep Research Mode: OFF');
            }
            
            // Update icon
            const iconSvg = `
                <svg width="28" height="28" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
                    <!-- Telescope tube -->
                    <path d="M12 21v-3" stroke="currentColor" stroke-width="1.25" stroke-linecap="round" stroke-linejoin="round"/>
                    <path d="M6 3h12" stroke="currentColor" stroke-width="1.25" stroke-linecap="round" stroke-linejoin="round"/>
                    <path d="M6 3l2 2" stroke="currentColor" stroke-width="1.25" stroke-linecap="round" stroke-linejoin="round"/>
                    <path d="M18 3l-2 2" stroke="currentColor" stroke-width="1.25" stroke-linecap="round" stroke-linejoin="round"/>
                    <!-- Telescope body -->
                    <path d="M8 5h8" stroke="currentColor" stroke-width="1.25" stroke-linecap="round" stroke-linejoin="round"/>
                    <path d="M4 7h16" stroke="currentColor" stroke-width="1.25" stroke-linecap="round" stroke-linejoin="round"/>
                    <!-- Lens/objective -->
                    <circle cx="12" cy="7" r="2" stroke="currentColor" stroke-width="1.25" fill="${deepResearchMode ? 'currentColor' : 'none'}" opacity="${deepResearchMode ? '0.2' : '1'}"/>
                    <!-- Tripod/base -->
                    <path d="M12 18l-3-3" stroke="currentColor" stroke-width="1.25" stroke-linecap="round" stroke-linejoin="round"/>
                    <path d="M12 18l3-3" stroke="currentColor" stroke-width="1.25" stroke-linecap="round" stroke-linejoin="round"/>
                    <path d="M9 15h6" stroke="currentColor" stroke-width="1.25" stroke-linecap="round" stroke-linejoin="round"/>
                    <!-- Star indicator when active -->
                    ${deepResearchMode ? `
                        <circle cx="12" cy="7" r="0.8" fill="currentColor" opacity="0.9"/>
                        <path d="M10 5l2 2-2 2M14 5l-2 2 2 2" stroke="currentColor" stroke-width="0.6" opacity="0.7"/>
                    ` : ''}
                </svg>
            `;
            button.innerHTML = iconSvg;
        }
        
        // Save state
        try {
            localStorage.setItem(STORAGE_KEY, deepResearchMode.toString());
        } catch (e) {
            console.warn('Could not save deep research mode state:', e);
        }
        
        // Show visual feedback
        showToggleFeedback(deepResearchMode);
    }

    /**
     * Show visual feedback when toggling
     */
    function showToggleFeedback(isActive) {
        const button = document.querySelector('.deep-research-toggle');
        if (button) {
            button.style.transform = 'scale(1.2)';
            setTimeout(() => {
                button.style.transform = '';
            }, 200);
        }
    }

    /**
     * Intercept form submission to add deep research mode flag
     */
    function interceptFormSubmission() {
        const container = findInputContainer();
        if (!container) return;

        const form = container.tagName === 'FORM' ? container : container.querySelector('form');
        if (!form) return;

        // Remove existing listener if any
        const originalSubmit = form.onsubmit;
        
        form.addEventListener('submit', function(e) {
            // Find the textarea/input
            const textarea = form.querySelector('textarea') || form.querySelector('input[type="text"]');
            if (textarea && textarea.value.trim()) {
                // Prepend a special marker to the message content when deep research mode is active
                // The backend will detect and remove this marker
                if (deepResearchMode) {
                    const originalValue = textarea.value.trim();
                    // Only add marker if not already present
                    if (!originalValue.startsWith('[DEEP_RESEARCH]')) {
                        textarea.value = '[DEEP_RESEARCH]' + originalValue;
                    }
                } else {
                    // Remove marker if present
                    textarea.value = textarea.value.replace(/^\[DEEP_RESEARCH\]/, '');
                }
                
                // Store in a global variable for potential external access
                window.__chainlitDeepResearchMode = deepResearchMode;
            }
        }, true);
    }

    /**
     * Inject toggle button into input area
     */
    function injectToggleButton() {
        const container = findInputContainer();
        if (!container) {
            console.warn('Could not find input container for deep research toggle');
            return;
        }

        // Check if button already exists
        if (container.querySelector('.deep-research-toggle')) {
            return;
        }

        // Find textarea
        const textarea = container.querySelector('textarea') || container.querySelector('input[type="text"]');
        if (!textarea) {
            console.warn('Could not find textarea for deep research toggle');
            return;
        }

        // Create toggle button
        const toggleButton = createToggleButton();

        // Try to insert before submit button, or after textarea
        const submitButton = container.querySelector('button[type="submit"]') || 
                             container.querySelector('button:not(.deep-research-toggle)');
        
        if (submitButton && submitButton.parentElement) {
            // Insert before submit button
            submitButton.parentElement.insertBefore(toggleButton, submitButton);
        } else {
            // Insert after textarea's parent
            const textareaParent = textarea.parentElement;
            if (textareaParent) {
                textareaParent.appendChild(toggleButton);
            } else {
                container.appendChild(toggleButton);
            }
        }

        // Set up form interception
        interceptFormSubmission();
    }

    /**
     * Initialize when DOM is ready
     */
    function init() {
        // Try immediately
        if (document.readyState === 'loading') {
            document.addEventListener('DOMContentLoaded', injectToggleButton);
        } else {
            injectToggleButton();
        }

        // Also try after a delay (Chainlit might load components dynamically)
        setTimeout(injectToggleButton, 500);
        setTimeout(injectToggleButton, 1500);
        setTimeout(injectToggleButton, 3000);

        // Watch for DOM changes (Chainlit uses React and might update dynamically)
        const observer = new MutationObserver(function(mutations) {
            if (!document.querySelector('.deep-research-toggle')) {
                injectToggleButton();
            }
        });

        observer.observe(document.body, {
            childList: true,
            subtree: true
        });
    }

    // Start initialization
    init();

    // Export state getter for potential external access
    window.getDeepResearchMode = function() {
        return deepResearchMode;
    };

    console.log('Deep Research Toggle initialized');
})();

