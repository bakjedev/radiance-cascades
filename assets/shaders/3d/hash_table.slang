module hash_table;

public typealias Key = uint64_t;
public typealias Value = uint32_t;

public struct Entry {
    public Atomic<Key> key;
    public Atomic<Value> value;
}

public struct HashTable {
    Entry* entries;
    Atomic<uint32_t>* counter; // used to assign values, reset to 0 every frame
    Atomic<uint64_t>* keys; // index -> key mapping
    uint32_t capacity_mask; // entry count - 1 (where entry count must be multiple of 2)

    // https://github.com/markjarzynski/PCG3D/blob/master/pcg3d.hlsl
    uint32_t hash(Key key) {
        uint32_t3 value = uint32_t3((uint32_t)(key >> 32), (uint32_t)(key), 0);
        value = value * 1664525u + 1013904223u;

        value.x += value.y*value.z;
        value.y += value.z*value.x;
        value.z += value.x*value.y;

        value ^= value>>16u;

        value.x += value.y*value.z;
        value.y += value.z*value.x;
        value.z += value.x*value.y;

        return value.x;
    }

    public uint32_t insert(Key key) {
        uint32_t start = hash(key);
        for (uint32_t idx = start;; idx++) {
            idx &= capacity_mask; // will go on forever wrapping around forever and ever and ever :D

            Key prev_key = entries[idx].key.compareExchange(Key::maxValue, key);

            if (prev_key == key) return entries[idx].value.load();

            if (prev_key == Key::maxValue) {
                uint32_t prev_counter = counter->add(1);
                entries[idx].value.store(prev_counter);
                return prev_counter;
            }
        }
    }

    public uint32_t get(Key key) {
        uint32_t start = hash(key);
        for (uint32_t idx = start;; idx++) {
            idx &= capacity_mask;

            Key stored_key = entries[idx].key.load();

            if (stored_key == key) {
                return entries[idx].value.load();
            } else if (stored_key == Key::maxValue) {
                return uint32_t::maxValue;
            }
        }
    }

    public Key get_key(uint32_t index) {
        uint32_t size = size();
        if (index >= size) return Key::maxValue;
        return keys[index].load();
    }

    public uint32_t size() {
        return counter->load();
    }
}