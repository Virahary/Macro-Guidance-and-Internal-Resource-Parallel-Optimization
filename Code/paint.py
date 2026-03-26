import matplotlib.pyplot as plt

# Data points
locations = ['Las Vegas', 'Orlando', 'New York', 'West Palm Beach', 'Philadelphia', 'Dallas']
x_coords = [0.204, 0.193, 0.608, 0.433, 0.874, 0.554]
y_coords = [0.567, 0.823, 1.974, -0.207, -0.424, -0.375]

# Enhanced visualization
plt.figure(figsize=(10, 7))
plt.scatter(x_coords, y_coords, color='dodgerblue', edgecolor='black', s=100, alpha=0.8)

# Annotate points with better alignment and styling
for loc, x, y in zip(locations, x_coords, y_coords):
    plt.text(x, y, loc, fontsize=10, ha='right' if x > 0.5 else 'left',
             va='bottom' if y > 0 else 'top', color='darkblue')

# Adding grid, labels, and title with enhanced styling
plt.grid(True, linestyle='--', alpha=0.5)
plt.axhline(0, color='gray', linewidth=1.0, linestyle='--', alpha=0.7)
plt.axvline(0, color='gray', linewidth=1.0, linestyle='--', alpha=0.7)

plt.xlabel('DC', fontsize=14, color='darkblue')
plt.ylabel('SC', fontsize=14, color='darkblue')
plt.title('Sustainable Tourism Evaluation Chart', fontsize=16, color='darkgreen', fontweight='bold')

# Adjusting ticks and limits for better readability
plt.xticks(fontsize=12, color='black')
plt.yticks(fontsize=12, color='black')
plt.xlim(-0.1, 1.0)
plt.ylim(-0.5, 2.2)

# Adding a legend
plt.legend(['Cities'], loc='upper left', fontsize=12, frameon=False)

plt.show()

