// House Price Predictor Web App JavaScript

document.addEventListener('DOMContentLoaded', function() {
    const form = document.getElementById('predictionForm');
    const resultsCard = document.getElementById('resultsCard');
    const predictedPrice = document.getElementById('predictedPrice');
    const confidence = document.getElementById('confidence');

    // Form submission handler
    form.addEventListener('submit', async function(e) {
        e.preventDefault();
        
        // Show loading state
        const submitBtn = form.querySelector('button[type="submit"]');
        const originalText = submitBtn.innerHTML;
        submitBtn.innerHTML = '<i class="fas fa-spinner fa-spin me-2"></i>Predicting...';
        submitBtn.disabled = true;
        
        // Collect form data
        const formData = {
            square_footage: document.getElementById('square_footage').value,
            district: document.getElementById('district').value,
            lot_size: document.getElementById('lot_size').value,
            property_age: document.getElementById('property_age').value,
            bathrooms: document.getElementById('bathrooms').value,
            sale_year: document.getElementById('sale_year').value
        };
        
        try {
            // Send prediction request
            const response = await fetch('/predict', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify(formData)
            });
            
            if (!response.ok) {
                throw new Error('Prediction failed');
            }
            
            const result = await response.json();
            
            // Display results with animation
            displayResults(result);
            
        } catch (error) {
            console.error('Error:', error);
            showError('Prediction failed. Please try again.');
        } finally {
            // Reset button
            submitBtn.innerHTML = originalText;
            submitBtn.disabled = false;
        }
    });
    
    function displayResults(result) {
        // Animate price display
        const price = result.predicted_price;
        predictedPrice.textContent = price;
        confidence.textContent = result.confidence;
        
        // Show results card with animation
        resultsCard.style.display = 'block';
        resultsCard.style.opacity = '0';
        resultsCard.style.transform = 'translateY(20px)';
        
        setTimeout(() => {
            resultsCard.style.transition = 'all 0.5s ease';
            resultsCard.style.opacity = '1';
            resultsCard.style.transform = 'translateY(0)';
        }, 100);
        
        // Scroll to results
        resultsCard.scrollIntoView({ behavior: 'smooth', block: 'center' });
        
        // Add success animation
        predictedPrice.style.animation = 'pulse 1s ease-in-out';
        setTimeout(() => {
            predictedPrice.style.animation = '';
        }, 1000);
    }
    
    function showError(message) {
        // Create error alert
        const alert = document.createElement('div');
        alert.className = 'alert alert-danger alert-dismissible fade show position-fixed';
        alert.style.top = '20px';
        alert.style.right = '20px';
        alert.style.zIndex = '9999';
        alert.innerHTML = `
            <i class="fas fa-exclamation-triangle me-2"></i>
            ${message}
            <button type="button" class="btn-close" data-bs-dismiss="alert"></button>
        `;
        
        document.body.appendChild(alert);
        
        // Auto-remove after 5 seconds
        setTimeout(() => {
            if (alert.parentNode) {
                alert.remove();
            }
        }, 5000);
    }
    
    // Add input validation
    const inputs = form.querySelectorAll('input, select');
    inputs.forEach(input => {
        input.addEventListener('input', function() {
            this.classList.remove('is-invalid');
        });
    });
    
    // Add sample data button
    const sampleDataBtn = document.createElement('button');
    sampleDataBtn.type = 'button';
    sampleDataBtn.className = 'btn btn-outline-secondary btn-sm ms-2';
    sampleDataBtn.innerHTML = '<i class="fas fa-magic me-1"></i>Sample Data';
    sampleDataBtn.onclick = fillSampleData;
    
    const submitContainer = form.querySelector('.text-center');
    submitContainer.appendChild(sampleDataBtn);
    
    function fillSampleData() {
        document.getElementById('square_footage').value = '2500';
        document.getElementById('district').value = 'District 3';
        document.getElementById('lot_size').value = '8000';
        document.getElementById('property_age').value = '15';
        document.getElementById('bathrooms').value = '3.5';
        document.getElementById('sale_year').value = '2024';
    }
});

// Add CSS animations
const style = document.createElement('style');
style.textContent = `
    @keyframes pulse {
        0% { transform: scale(1); }
        50% { transform: scale(1.05); }
        100% { transform: scale(1); }
    }
    
    .card {
        transition: all 0.3s ease;
    }
    
    .card:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(0,0,0,0.15) !important;
    }
    
    .btn {
        transition: all 0.3s ease;
    }
    
    .form-control:focus, .form-select:focus {
        border-color: #0d6efd;
        box-shadow: 0 0 0 0.2rem rgba(13, 110, 253, 0.25);
    }
`;
document.head.appendChild(style); 