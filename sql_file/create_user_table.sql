-- 创建用户表
CREATE TABLE users (
    id SERIAL PRIMARY KEY,        -- 自增主键
    name VARCHAR(50) NOT NULL,    -- 姓名
    age INT,                     -- 年龄
    email VARCHAR(100)           -- 邮箱
);

-- 插入测试数据
INSERT INTO users (name, age, email) 
VALUES ('张三', 20, 'zhangsan@qq.com');

-- 查询数据
SELECT * FROM users;