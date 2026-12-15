module hash_table;

public typealias Key = uint64_t;
public typealias Value = uint32_t;

public struct Entry {
    public Atomic<Key> key;
    public Value value;
}

public struct HashTable {
    Entry* entries;
    Atomic<uint32_t>* counter; // used to assign values, reset to 0 every frame
    uint64_t* keys; // index -> key mapping, not atomic meaning you shouldnt insert and get_key at the same time
    uint32_t capacity_mask; // entry count - 1 (where entry count must be a power of 2)
    uint32_t entry_count;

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

    public void insert(Key key) {
        if (key == Key::maxValue) return;

        uint32_t idx = hash(key) & capacity_mask;
        for (uint32_t i = 0; i <= capacity_mask;) { // if it reaches capacity_mask + 1 its full.
            Key prev_key = entries[idx].key.compareExchange(Key::maxValue, key);

            if (prev_key == Key::maxValue) { // winner, meaning only one thread gets this bit at once
                uint32_t prev_counter = counter->add(1);
                if (prev_counter < entry_count) {
                    keys[prev_counter] = key;
                    entries[idx].value = prev_counter;
                }
                return;
            }

            if (prev_key == key) return;

            idx = (idx + 1) & capacity_mask;
            i++;
        }
    }

    public uint32_t get(Key key) {
        uint32_t idx = hash(key) & capacity_mask;
        for (uint32_t i = 0; i <= capacity_mask;) {
            Key stored_key = entries[idx].key.load();
            if (stored_key == key) {
                return entries[idx].value;
            }
            if (stored_key == Key::maxValue) {
                return uint32_t::maxValue;
            }

            idx = (idx + 1) & capacity_mask;                    
            i++;
        }
        return uint32_t::maxValue;
    }

    public Key get_key(uint32_t index) {
        uint32_t size = size();
        if (index >= size) return Key::maxValue;
        return keys[index];
    }

    public uint32_t size() {
        return min(entry_count, counter->load());
    }
}