def decision_function_dual(kernel, X, support_vectors, dual_coefficients,
                           intercept):
    # Add code here to emulate the decision function
    # This is probably not the right answer!!
    return np.zeros((200, 200))


Z_dual = decision_function_dual(kernel, X_test, support_vectors,
                                dual_coefficients, intercept)
plot_data(X, y, "Dual decision function")
plot_decision(XX, YY, Z_dual)

if np.allclose(Z_dual.flatten(), Z_scikit.flatten()):
    print("Dual decision function correct")
else:
    print("Broken dual decision function?")
