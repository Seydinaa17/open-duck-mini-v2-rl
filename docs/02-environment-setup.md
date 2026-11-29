
## Working versions
```
brax==0.14.2
jax==0.9.2
jaxlib==0.9.2
mujoco==4.0.1
mujoco-mjx==4.0.1
playground==0.0.5
```

brax 0.14.2 failed with the newest JAX (device_put_replicated was removed), so JAX was downgraded to a version below 0.10.
